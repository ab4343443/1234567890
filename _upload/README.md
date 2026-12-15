# 食谱智能适配生成器

基于 **Streamlit + OpenAI 兼容接口**，根据现有食材、忌口、预算上限、最长烹饪时间和难度，自动生成结构化食谱。

## 功能特性

- 输入现有食材、忌口食材（支持英文逗号 / 中文逗号 / 顿号 / 换行分隔）
- 支持预算上限、最长烹饪时间、难度选择
- 强制模型返回标准 JSON，带正则剥离代码围栏的健壮解析
- 忌口子串包含校验（保守策略：忌口「葱」会命中「洋葱」）
- JSON 解析失败或命中忌口时自动重试（最多 3 次），并回喂失败原因
- 结果可视化展示（耗时 / 预算 / 难度指标卡、食材表、分步操作、火候说明、补缺清单）
- API Key 从 `.env` 读取，绝不硬编码；缺失时页面友好提示

## 项目结构

```
recipe_app/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 快速开始

```bash
cd recipe_app
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## .env 使用说明

1. 复制模板：

   ```bash
   # Windows PowerShell
   Copy-Item .env.example .env
   # macOS / Linux
   cp .env.example .env
   ```

2. 编辑 `.env`，至少填写 `API_KEY`：

   ```ini
   API_KEY=sk-xxxxxxxx
   BASE_URL=https://api.deepseek.com/v1
   MODEL_NAME=deepseek-chat
   ```

3. 按需修改 `BASE_URL` / `MODEL_NAME`。常见 OpenAI 兼容平台：

   | 平台 | BASE_URL | 模型示例 |
   | --- | --- | --- |
   | OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
   | DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
   | 通义千问（兼容模式） | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
   | Moonshot | `https://api.moonshot.cn/v1` | `moonshot-v1-8k` |

4. **不要把 `.env` 提交到 Git**。`.gitignore` 已忽略 `.env`，请勿使用 `git add -f .env` 强行提交；也不要把密钥写入代码或 README。

5. 未检测到 `API_KEY` 时，页面会直接显示友好错误提示并停止，不会抛出异常崩溃。
