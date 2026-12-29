# Mazu — 能记住项目决策的 AI 编程助手

[English](README.md) · **简体中文** · [日本語](README.ja.md)

Mazu 在终端中运行，把项目记忆保存在 `.mazu/` 目录中。你可以用 Git 检查点同时恢复代码和项目记忆，也可以查看模型调用的预估费用。项目目前处于 Alpha 阶段，采用 MIT 许可证。

## 先试一次回滚

需要 Python 3.11 或更高版本以及 Git，并提前配置好 Git 提交所需的用户名和邮箱。在一个**新建的临时目录**中试用。这个示例不调用模型，也不需要 API 密钥。

```bash
python -m pip install "mazu[openai]"
mkdir mazu-demo
cd mazu-demo
mazu init
python -c "from pathlib import Path; Path('hello.py').write_text('print(42)')"
mazu checkpoint
```

看到 `Checkpoint cp_000001 saved` 后，修改文件并检查差异。

```bash
python -c "from pathlib import Path; Path('hello.py').write_text('print(0)')"
mazu checkpoint diff
mazu rollback
python hello.py
```

确认差异中列出了 `hello.py`。仅在这个示例目录中输入 `y` 确认回滚。最后一条命令应再次输出 `42`。回滚可能丢弃未提交的修改并删除未跟踪的文件。操作真实项目前请先备份。

## 选择模型

**本地模型**：启动支持工具调用的模型服务，把 `MODEL_ID` 换成服务实际提供的模型名称。LM Studio 的默认地址是 `http://localhost:1234/v1`。

```bash
mazu chat --model local:MODEL_ID
```

如果使用 Ollama，可先设置服务地址。该设置会持久保存并对所有项目生效。用 `mazu config unset local_base_url` 恢复默认值。环境变量 `MAZU_LOCAL_BASE_URL` 的优先级更高。

```bash
mazu config set local_base_url http://localhost:11434/v1
mazu chat --model local:MODEL_ID
```

**云端模型**：运行 `mazu setup`，选择 DeepSeek，并在不回显输入的提示处粘贴 API 密钥。向导会将密钥保存到 `~/.mazu/config.toml`。远程服务会收到提示词及随请求发送的项目上下文。验证密钥和聊天都可能产生费用。

```bash
mazu chat --model deepseek:deepseek-chat --max-cost 0.50
```

费用按估算价格计算，每次调用结束后才检查上限，因此可能超支。缺少模型定价信息时无法执行费用上限。

## 跨会话记忆

试着说：“请记住，这个项目的集成测试使用 PostgreSQL。”等待保存确认后输入 `/checkpoint`。打开新会话，询问集成测试该用什么数据库。也可以在项目目录运行 `mazu memory list` 查看已保存的记忆，或用 `mazu timeline` 查看检查点。

## 安全与限制

命令拦截规则不能提供沙箱隔离。技能会以当前用户的权限运行 Python 代码。启用 `--allow-shell` 或无人值守运行前，请在不含密钥和私有文件的隔离环境中操作。

英文参考资料：[命令](README.md#commands) · [安全说明](README.md#safety-model) · [已知限制](README.md#known-limitations) · [回滚演示](docs/demo.md)

基于英文版 [092b078](https://github.com/turgutino/Mazu/blob/092b078/README.md) 的入门指南。
