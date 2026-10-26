# envman

管理**不同系统环境之间的切换**、**工具与软件的安装 / 更新 / 卸载**，并接入 **Claude 大模型**做你的系统助手：
备份重要文件、清理非必要文件、系统优化、软件与权限管理、AI 工具权限管理。核心零依赖（Python ≥ 3.11），AI 功能需 `anthropic` SDK。

- **环境（profile）**：一个 TOML 文件，定义环境变量、`PATH` 前置目录、需要的工具；支持 `extends` 继承。
- **无痕切换**：`envman use work` 会先还原上一个环境（恢复被覆盖的变量、删除新增的变量、移除 PATH 条目），再应用新环境。
- **工具管理**：统一接口支持 `apt` / `brew` / `pip` / `npm` / `cargo` / 自定义 `script`，可查询已装版本、检查过期、一键更新。
- 支持 bash / zsh / fish，`--dry-run` 可预览所有安装命令。

## 安装

```sh
pip install -e .
# 在 ~/.bashrc 或 ~/.zshrc 加入（fish: envman init fish | source）
eval "$(envman init bash)"
```

## 配置

配置目录为 `~/.config/envman`（可用 `ENVMAN_HOME` 覆盖）。参考 `examples/`：

```
~/.config/envman/
├── profiles/base.toml  work.toml  personal.toml
├── tools.toml        # 工具注册表
├── ai.toml           # AI 模型设置（可选）
├── policy.toml       # AI 权限策略（可选）
├── state.json / audit.log      # 自动生成
└── backups/  trash/            # 备份与回收站
```

profile 示例：

```toml
description = "work machine"
extends = "base"          # 继承，子环境覆盖父环境

[env]
AWS_PROFILE = "work"      # 支持 ~ 与 $VAR 展开

[path]
prepend = ["~/.local/bin"]

[tools]
ripgrep = "latest"        # 或具体版本 "14"
```

tools.toml 示例：

```toml
[tools.ripgrep]
provider = "apt"          # apt | brew | pip | npm | cargo | script
package = "ripgrep"

[tools.uv]                # script：完全自定义命令，{version} 会被替换
provider = "script"
install = "curl -LsSf https://astral.sh/uv/install.sh | sh"
update  = "uv self update"
remove  = "rm -f ~/.local/bin/uv"
version = "uv --version | awk '{print $2}'"
latest  = "..."           # 可选，用于 outdated 检查
```

## 用法

```sh
envman profile new dev        # 生成模板
envman profile list           # 列出（* 为当前）
envman profile show work

envman use work               # 切换环境（当前 shell 生效）
envman use personal --sync    # 切换并安装该环境要求的工具
envman current
envman off                    # 退出环境，恢复原样

envman tool list              # 已注册工具及安装版本
envman tool list --outdated   # 只显示有新版本的
envman tool install ripgrep httpie@3.2.0
envman tool update --all      # 或 envman tool update ripgrep
envman tool remove httpie
envman sync work              # 安装 profile 所需的全部工具
envman -n tool install ripgrep   # --dry-run：只打印命令
```

## AI 系统助手

```sh
pip install -e '.[ai]'
export ANTHROPIC_API_KEY=sk-ant-...      # 或使用 `ant auth login`
envman ai "帮我看看磁盘为什么满了，把能清的缓存清掉，重要的文档先备份"
envman ai                                # 交互模式
envman -n ai "优化一下系统"               # dry-run：AI 只能看、不能改
```

AI 不能直接执行任意命令，只能调用 envman 提供的约 35 个**动作**，每个动作有风险等级：

| 等级 | 例子 | 默认 |
|---|---|---|
| `read` | 系统信息、目录/磁盘占用、垃圾扫描、已装软件、应用权限、AI 工具扫描 | allow |
| `write` | 备份文件、移入回收站、恢复、chmod、安装/更新开发工具 | ask（逐条确认） |
| `system` | 系统软件装卸、自启服务开关、优化任务、应用/AI 工具权限修改、清空回收站 | ask |
| `run_command` | 任意命令 | **deny** |

安全设计：

- **权限策略** `policy.toml`：按等级或单个动作设为 allow / ask / deny（`envman perm list / set / protect / reset`）。AI 无法修改策略；被拒绝后被要求不得绕过。
- **受保护路径**：系统目录（/etc、/usr…）、家目录本身、`~/.ssh`、`~/.gnupg`、envman 自身数据，以及你添加的路径，任何情况下不会被删除或改权限；疑似密钥文件（`.env`、`*.pem`、`id_rsa`…）AI 不可读取。
- **可撤销**：删除 = 移入 envman 回收站（`envman file untrash <id>` 恢复）；备份恢复到新目录，不覆盖原文件。
- **审计日志**：AI 与命令行的每次操作都记录在 `audit.log`（`envman audit`）。
- AI 不会替你打开 Claude Code 的 `bypassPermissions` 或 Codex 的 `never` / `danger-full-access`，只能由你手动设置。
- 默认模型 `claude-opus-5-5`，并开启服务端 fallback（安全拒答时自动换备用模型），可在 `ai.toml` 关闭；见 `examples/ai.toml`。

## 文件、系统、软件、AI 工具（不用 AI 也能直接用）

```sh
# 文件
envman file backup ~/Documents/合同 --label contracts
envman file backups
envman file restore <id> [--to DIR]      # 恢复到新目录，不覆盖原文件
envman file junk [~/projects]           # 缓存、回收站、__pycache__、node_modules、旧日志
envman file trash PATH...                # 移入回收站（可恢复）
envman file trash-list
envman file untrash <id>
envman file empty-trash --days 30        # 唯一真正删除的命令
envman file perms ~                      # 找出全局可写、密钥文件权限过宽
envman file chmod ~/.config/x/token 600

# 系统
envman sys info | top | services | analyze | tasks
envman sys optimize apt-clean            # 固定的安全任务清单：包缓存、journal、fstrim、swappiness…
envman sys service bluetooth.service off

# 软件（apt / brew / flatpak / snap / pip / npm / cargo / macOS 应用）
envman app list python                   # 跨来源搜索已装软件
envman app install htop --source apt
envman app perms org.mozilla.firefox --source flatpak
envman app perm-set org.mozilla.firefox --nofilesystem=home --source flatpak
envman app perm-set spotify disconnect spotify:camera --source snap

# AI 工具权限（Claude Code / Codex 可直接编辑，其它工具给出配置位置）
envman aitools scan                      # 检测 AI 工具 + 当前 shell 暴露了哪些 API Key 变量
envman aitools show claude-code
envman aitools rule deny 'Bash(rm:*)'    # 写入 ~/.claude/settings.json（自动备份原文件）
envman aitools mode plan
envman aitools codex sandbox_mode workspace-write
```

## 原理

子进程无法修改父 shell 的环境，所以 `envman use` 把 `export/unset` 代码打印到 stdout，由 `envman init` 生成的 shell 函数 `eval`。envman 用 `ENVMAN_ACTIVE / ENVMAN_VARS / ENVMAN_PATH / ENVMAN_ORIG_*` 记录自己改过什么，从而可以精确还原。

## 开发

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

新增包管理器：在 `src/envman/providers.py` 里继承 `Provider`，实现命令构造与版本查询，并加入 `PROVIDERS`。
新增 AI 动作：在 `src/envman/ai/actions.py` 用 `action(name, risk, description, params, required)` 注册。

| 模块 | 作用 |
|---|---|
| `config.py` / `shell.py` | 环境 profile 加载与 shell 切换 |
| `providers.py` / `tools.py` | 包管理器后端、开发工具生命周期 |
| `policy.py` | 权限策略、受保护路径、审计日志 |
| `files.py` | 备份、回收站、垃圾扫描、文件权限 |
| `system.py` | 系统信息、服务、分析与优化任务 |
| `apps.py` | 已装软件清单、系统软件装卸、应用沙箱权限 |
| `aitools.py` | AI 工具检测与权限配置 |
| `ai/agent.py` / `ai/actions.py` | Claude 工具调用循环与动作注册表 |
