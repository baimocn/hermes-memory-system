# Hermes Memory System

给 [Claude Code](https://docs.anthropic.com/en/docs/claude-code) 用的长期记忆系统：一个 Python MCP 服务器（vmem）加一组 hooks，让 Claude Code 跨会话记住偏好、教训和经验，并在需要时自动召回。

## 它做什么

- **vmem MCP 服务器**（`.claude/mcp-servers/`）：SQLite 存储（FTS5 全文检索 + 向量检索），提供记忆的存取、搜索、用户画像、教训召回等工具；schema 通过 `migrations.py` 版本化迁移。
- **Hooks**（`.claude/hooks/`）：
  - `hermes-profile-session-hook.py` — SessionStart 时注入用户画像 + 近期记忆 + 教训
  - `hermes-recall-hook.py` — 每条用户消息自动搜索相关记忆并注入
  - `hermes-preference-hook.py` — 从对话中提取偏好
  - `hermes-error-hook.py` — 工具报错后记录错误因果链
  - `hermes-introspect-hook.py` — SessionEnd 时自省 + 垃圾回收
  - `hermes-review-hook.py` — SessionEnd 时会话复盘
- **CLAUDE.md**：给 Claude Code 的全局行为规则（何时必须查记忆等）。

## 安装

本仓库是 `~/.claude/` 目录的快照，安装即把内容放到对应位置：

1. 把 `.claude/mcp-servers/` 和 `.claude/hooks/` 复制到你的 `~/.claude/` 下。
2. 在 `~/.claude/.mcp.json` 中注册 vmem 服务器（指向 `mcp-servers/vmem-server.py`），在 `~/.claude/settings.json` 中按 `.claude/settings.json` 的结构配置 hooks。**注意**：`settings.json` 里的 `ANTHROPIC_AUTH_TOKEN` 是占位符 `REPLACE_WITH_YOUR_TOKEN`，换成你自己的 token，或直接删掉该键改用环境变量——不要把真实 token 提交到任何仓库。
3. 把 `CLAUDE.md` 放到 `~/.claude/CLAUDE.md`（全局规则）或项目根目录。
4. 重启 Claude Code 加载 MCP 服务器。

依赖：Python 3.10+；向量编码用到 `sentence-transformers`（缺失时自动降级为纯文本检索）。记忆数据存放在 `~/.claude/memory/vmem.db`（SQLite）。

## 运行测试

```bash
pip install pytest numpy
python -m pytest tests/ -q
```

测试使用临时目录里的合成数据库，不依赖本地真实数据。

## 说明

- `tests/test_backward_compat.py` 等用例原本针对真实历史数据库编写，在全新合成库上会有预期内的失败（断言的是"已有数据不丢失"）。
- 记忆系统的价值 = 读取频率 × 读取质量：只写不读等于没有记忆（详见 `CLAUDE.md`）。
