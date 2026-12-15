# -*- coding: utf-8 -*-
"""
食谱智能适配生成器
==================
基于 Streamlit + OpenAI 兼容接口，根据现有食材 / 忌口 / 预算 / 时长 / 难度生成食谱。

代码分层：
1. 配置加载
2. 提示词（系统提示词 + 用户消息构造）
3. 工具函数（文本拆分、JSON 提取、忌口校验、模型调用、带重试的生成主函数）
4. UI（Streamlit 页面与结果展示）
"""

import json
import os
import re
from typing import Any, Dict, List, Tuple

import openai
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# 一、配置加载
# ============================================================
# 配置读取顺序：优先 st.secrets（Streamlit Cloud 线上），读不到再回退 .env（本地运行）；API Key 严禁硬编码
load_dotenv()


def get_setting(name: str, default: str = "") -> str:
    """优先取 st.secrets，取不到（本地无 secrets.toml）时回退到 .env。"""
    try:
        secret = st.secrets.get(name)
    except Exception:
        secret = None
    if secret:
        return str(secret).strip()
    return os.getenv(name, default).strip()


API_KEY = get_setting("API_KEY")
BASE_URL = get_setting("BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = get_setting("MODEL_NAME", "gpt-4o-mini")

MAX_ATTEMPTS = 4        # 首次请求 1 次 + 最多重试 3 次
REQUEST_TIMEOUT = 60    # 单次请求超时（秒）
TEMPERATURE = 0.3       # 低温以保证 JSON 输出稳定


# ============================================================
# 二、提示词
# ============================================================
SYSTEM_PROMPT = """你是食谱智能适配生成器。
用户传入参数：现有食材列表、忌口食材清单、预算上限、允许烹饪时长、难度类型（简单 / 中等 / 困难）。

硬性规则：
1. 优先使用用户已有的食材；绝对不能出现忌口清单里任何食材；
2. 食材用量使用家用通俗单位：个、根、勺、克，不要只用专业单位；
3. 输出字段：菜名、实际烹饪耗时、预估总预算、难度标签、食材明细、分步操作、火候说明、需要额外购买的补缺食材清单；
4. 只返回标准 JSON，禁止输出任何额外文字、注释、Markdown、解释性语句；
5. 必须额外返回 dark 字段：仅当食材搭配明显离谱、反常到不像正常家常菜（例如"汤圆+辣椒面+巧克力"这类怪异组合）时才返回 true；合理的家常搭配一律返回 false，宁可不判 true，也绝不能误伤正常菜谱。

固定输出结构：
{
    "dish_name": "",
    "cook_time": "",
    "estimated_budget": "",
    "difficulty": "",
    "dark": false,
    "ingredients": [{"name": "", "amount": ""}],
    "steps": ["步骤描述1", "步骤描述2"],
    "fire_control": "",
    "missing_ingredients": []
}"""


def build_user_prompt(
    ingredients: List[str],
    forbidden: List[str],
    budget: int,
    minutes: int,
    difficulty: str,
) -> str:
    """构造用户消息，并明确告知预算单位为人民币元。"""
    return (
        f"现有食材：{'、'.join(ingredients)}\n"
        f"忌口食材：{'、'.join(forbidden) if forbidden else '无'}\n"
        f"预算上限：{budget} 元人民币（预算上限单位为人民币元）\n"
        f"允许烹饪时长：{minutes} 分钟\n"
        f"难度类型：{difficulty}\n\n"
        "请严格按固定结构只返回 JSON。"
    )


# ============================================================
# 三、工具函数
# ============================================================
_SPLIT_RE = re.compile(r"[,，、\r\n]+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def split_items(text: str) -> List[str]:
    """按英文逗号 / 中文逗号 / 顿号 / 换行拆分输入，去空白并过滤空项。"""
    parts = _SPLIT_RE.split(text or "")
    return [part.strip() for part in parts if part.strip()]


def extract_json(text: str) -> Dict[str, Any]:
    """
    从模型返回文本中提取 JSON：
    1. 优先剥离 ```json ... ``` 代码围栏；
    2. 无围栏时截取第一个 "{" 到最后一个 "}" 之间的内容；
    3. 再执行 json.loads，失败则抛错（由上层计入重试）。
    """
    if not text or not text.strip():
        raise ValueError("模型返回内容为空")

    content = text.strip()
    fence = _FENCE_RE.search(content)
    if fence:
        content = fence.group(1).strip()
    else:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("返回内容中没有找到完整的 JSON 对象")
        content = content[start : end + 1]

    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("JSON 顶层不是对象")
    return data


def find_forbidden_hits(recipe: Dict[str, Any], forbidden_words: List[str]) -> List[str]:
    """
    校验食谱是否命中忌口，返回命中的忌口词列表（已去重排序）。

    取舍说明：采用 "子串包含" 的保守策略 —— 忌口词只要是食材名的子串即判定命中。
    例如忌口 "葱" 会命中 "洋葱"、"小葱"、"葱花"。这样宁可误杀（多过滤一些菜谱），
    也不漏检，避免把用户真正忌口的食材端上桌。
    """
    if not forbidden_words:
        return []

    # 收集 ingredients 中每个 name 与 missing_ingredients 的每一项
    names: List[str] = []
    for item in recipe.get("ingredients") or []:
        if isinstance(item, dict):
            names.append(str(item.get("name", "")))
        else:
            names.append(str(item))

    missing = recipe.get("missing_ingredients") or []
    if isinstance(missing, list):
        names.extend(str(entry) for entry in missing)

    hits = set()
    for name in names:
        if not name:
            continue
        for word in forbidden_words:
            if word and word in name:
                hits.add(word)
    return sorted(hits)


def is_dark_recipe(recipe: Dict[str, Any]) -> bool:
    """判断模型返回的 dark 字段是否为 true（兼容布尔值与字符串写法）。"""
    value = recipe.get("dark")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


# 运行时 CSS：仅覆盖页面背景、文字颜色与顶部提示条，不改动输入框等控件外观
DARK_CSS = """
<style>
.stApp { background-color: #000000 !important; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #000000 !important; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 4rem !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp strong, .stApp em,
.stApp [data-testid="stWidgetLabel"] p,
.stApp label {
    color: #F5F5F5 !important;
}
/* 信息提示框等容器保持浅色底 + 深色字，避免白字贴在浅色底上 */
.stApp [data-testid="stAlert"] p, .stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] div,
.stApp [data-baseweb="notification"] p, .stApp [data-baseweb="notification"] span,
.stApp [data-baseweb="notification"] div {
    color: #3B2F14 !important;
}
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricLabel"] *,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * {
    color: #FFFFFF !important;
}
.dark-banner {
    position: fixed; top: 0; left: 0; width: 100%; z-index: 1000000;
    background-color: #8B0000; color: #FFFFFF; text-align: center;
    padding: 10px 12px; font-size: 16px; font-weight: 700; letter-spacing: 2px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.6);
}
</style>
<div class="dark-banner">⚠️ 黑暗料理</div>
"""


def call_model(messages: List[Dict[str, str]]) -> str:
    """
    调用 OpenAI 兼容接口并返回文本。
    首次带上 response_format=json_object；若平台返回 400（不支持该参数），
    则去掉 response_format 降级重试一次。
    """
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    base_params: Dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "timeout": REQUEST_TIMEOUT,
    }

    try:
        response = client.chat.completions.create(
            **base_params, response_format={"type": "json_object"}
        )
    except openai.BadRequestError:
        # 平台不支持 response_format：去掉该参数降级重试
        response = client.chat.completions.create(**base_params)

    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise RuntimeError("模型返回内容为空")
    return content


def generate_recipe(
    user_prompt: str, forbidden_words: List[str]
) -> Tuple[Dict[str, Any], str, int]:
    """
    生成食谱主函数：首次请求 + 最多 3 次重试（共最多 4 次）。
    - JSON 解析失败 → 重试；
    - 命中忌口 → 重试；
    - 重试时把上一次的失败原因作为 user 消息回喂给模型，提高修正成功率。

    返回 (食谱 dict, 原始返回文本, 实际重试次数)；
    全部重试仍失败则抛出带最后失败原因的异常。
    """
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    last_reason = ""

    for attempt in range(MAX_ATTEMPTS):
        raw = call_model(messages)

        try:
            recipe = extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            last_reason = f"返回内容不是合法 JSON（{exc}）"
        else:
            hits = find_forbidden_hits(recipe, forbidden_words)
            if not hits:
                # attempt 即为已重试次数（首次成功为 0）
                return recipe, raw, attempt
            last_reason = "食材中出现了忌口：" + "、".join(hits)

        # 将本轮失败原因回喂给模型（最后一轮失败后不再追加）
        if attempt < MAX_ATTEMPTS - 1:
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上一次生成存在问题：{last_reason}。"
                        "请修正后重新只返回 JSON。"
                    ),
                }
            )

    raise RuntimeError(f"已尝试 {MAX_ATTEMPTS} 次仍失败。最后失败原因：{last_reason}")


# ============================================================
# 四、UI
# ============================================================
def render_recipe(recipe: Dict[str, Any], raw_json: str) -> None:
    """渲染生成结果（不使用裸 JSON 展示）。"""
    st.subheader(str(recipe.get("dish_name") or "未命名菜品"))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("实际耗时", str(recipe.get("cook_time") or "-"))
    with col2:
        st.metric("预估预算", str(recipe.get("estimated_budget") or "-"))
    with col3:
        st.metric("难度", str(recipe.get("difficulty") or "-"))

    # 食材明细
    st.markdown("#### 食材明细")
    rows: List[Dict[str, str]] = []
    for item in recipe.get("ingredients") or []:
        if isinstance(item, dict):
            rows.append(
                {
                    "食材": str(item.get("name", "")).strip(),
                    "用量": str(item.get("amount", "")).strip(),
                }
            )
        else:
            rows.append({"食材": str(item), "用量": ""})
    if rows:
        st.table(rows)
    else:
        st.write("（模型未提供食材明细）")

    # 分步操作
    st.markdown("#### 分步操作")
    steps = recipe.get("steps") or []
    if steps:
        for index, step in enumerate(steps, start=1):
            st.markdown(f"**{index}.** {step}")
    else:
        st.write("（模型未提供操作步骤）")

    # 火候说明
    st.markdown("#### 火候说明")
    fire_control = recipe.get("fire_control")
    if fire_control:
        st.info(str(fire_control))
    else:
        st.write("（模型未提供火候说明）")

    # 补缺食材
    st.markdown("#### 需要额外购买")
    missing = recipe.get("missing_ingredients") or []
    if missing:
        for entry in missing:
            st.markdown(f"- {entry}")
    else:
        st.success("无需额外购买")

    # 原始 JSON（默认折叠）
    with st.expander("查看原始 JSON"):
        st.code(raw_json, language="json")


def main() -> None:
    """渲染页面：收集表单输入 → 调用生成 → 展示结果。"""
    st.set_page_config(page_title="食谱智能适配生成器", page_icon="🍳", layout="centered")
    st.title("🍳 食谱智能适配生成器")
    st.caption("根据现有食材、忌口、预算与时间，自动生成可执行的菜谱。")

    # 启动时校验 API Key：缺失则友好提示并停止渲染
    if not API_KEY:
        st.error(
            "未检测到 API_KEY。本地运行请在项目根目录创建 .env 文件并填写 API_KEY"
            "（可参考 .env.example）；Streamlit Cloud 请在 App 的 Secrets 中配置 API_KEY。"
        )
        st.stop()

    with st.form("recipe_form"):
        ingredients_text = st.text_area(
            "现有食材（必填）",
            placeholder="例如：鸡蛋，番茄、土豆\n米饭",
            height=100,
        )
        forbidden_text = st.text_area(
            "忌口食材（可为空）",
            placeholder="例如：葱，香菜、花生",
            height=80,
        )
        budget = st.number_input(
            "预算上限（人民币元）",
            min_value=1,
            max_value=1000,
            value=30,
            step=1,
            format="%d",
        )
        minutes = st.slider(
            "最长烹饪时间（分钟）",
            min_value=5,
            max_value=180,
            value=30,
            step=5,
        )
        difficulty = st.selectbox("难度", ["简单", "中等", "困难"])
        submitted = st.form_submit_button("生成食谱", type="primary")

    if submitted:
        ingredients = split_items(ingredients_text)
        forbidden_words = split_items(forbidden_text)

        if not ingredients:
            st.warning("请先填写现有食材，再点击“生成食谱”。")
        else:
            with st.spinner("生成中"):
                try:
                    prompt = build_user_prompt(
                        ingredients, forbidden_words, int(budget), int(minutes), difficulty
                    )
                    recipe, raw, retries = generate_recipe(prompt, forbidden_words)
                    st.session_state["recipe"] = recipe
                    st.session_state["raw"] = raw
                    st.session_state["retries"] = retries
                    st.session_state["error"] = ""
                except openai.AuthenticationError:
                    st.session_state["recipe"] = None
                    st.session_state["error"] = (
                        "认证失败：API Key 无效或已过期，请检查 .env 中的 API_KEY。"
                    )
                except openai.RateLimitError:
                    st.session_state["recipe"] = None
                    st.session_state["error"] = "请求过于频繁或额度不足，请稍后再试。"
                except (openai.APIConnectionError, openai.APITimeoutError):
                    st.session_state["recipe"] = None
                    st.session_state["error"] = "网络连接失败或请求超时，请检查网络后重试。"
                except Exception as exc:  # 兜底：保证页面不崩溃
                    st.session_state["recipe"] = None
                    st.session_state["error"] = f"生成失败：{exc}"

    # 从 session_state 读取并展示结果，避免页面其他交互触发重复请求
    if st.session_state.get("error"):
        st.error(st.session_state["error"])

    if st.session_state.get("recipe"):
        # 黑暗料理：运行时 CSS 覆盖背景/文字并显示顶部提示条；正常菜谱保持淡黄主题
        if is_dark_recipe(st.session_state["recipe"]):
            st.markdown(DARK_CSS, unsafe_allow_html=True)
        if st.session_state.get("retries", 0) > 0:
            st.info(
                f"首次结果命中忌口，已自动重试 {st.session_state['retries']} 次后修正成功"
            )
        render_recipe(st.session_state["recipe"], st.session_state.get("raw", ""))


if __name__ == "__main__":
    main()
