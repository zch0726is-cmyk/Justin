# envman

管理**不同系统环境之间的切换**、**工具与软件的安装 / 更新 / 卸载**，并接入 **Claude 大模型**做你的系统助手：
备份重要文件、清理非必要文件、系统优化、软件与权限管理、AI 工具权限管理。核心零依赖（Python ≥ 3.11），AI 功能需 `anthropic` SDK。

- **环境（profile）**：一个 TOML 文件，定义环境变量、`PATH` 前置目录、需要的工具；支持 `extends` 继承。
- **无痕切换**：`envman use work` 会先还原上一个环境（恢复被覆盖的变量、删除新增的变量、移除 PATH 条目），再应用新环境。
- **工具管理**：统一接口支持 `apt` / `brew` / `pip` / `npm` / `cargo` / 自定义 `script`，可查询已装版本、检查过期、一键更新。
- **跨平台**：Linux、**macOS**、**Windows** 各有原生后端；支持 bash / zsh / fish / **PowerShell**，`--dry-run` 可预览所有改动。

## 安装

### macOS

```sh
# 方式一：安装脚本（需要 Python ≥ 3.11，没有的话先 brew install python@3.13）
curl -fsSL https://raw.githubusercontent.com/zch0726is-cmyk/Justin/main/install.sh | sh

# 方式二：Homebrew（发布后，把 release 里的 envman.rb 放进你的 tap）
brew install <你的用户名>/tap/envman

# 方式三：独立程序（不需要 Python）——从 Releases 下载 envman-macos-arm64.tar.gz（Apple 芯片）
# 或 envman-macos-x86_64.tar.gz（Intel），解压后把 envman 目录放到任意位置并加入 PATH。
# 浏览器下载的未签名程序会被 Gatekeeper 拦截：xattr -dr com.apple.quarantine envman
```

### Windows

```powershell
# 方式一：安装脚本（PowerShell；没有 Python 可加 -InstallPython 用 winget 自动安装）
irm https://raw.githubusercontent.com/zch0726is-cmyk/Justin/main/install.ps1 | iex

# 方式二：Scoop（发布后，把 release 里的 envman.json 放进你的 bucket）
scoop install <你的bucket>/envman

# 方式三：独立程序（不需要 Python）——从 Releases 下载 envman-windows-x64.zip，解压后把 envman 目录加入 PATH。
# 未签名的 exe 首次运行可能出现 SmartScreen 提示，选择“仍要运行”。
```

安装脚本会把 envman 装进独立虚拟环境、加入 PATH，并自动在 shell 配置里加上切换环境所需的一行
（zsh/bash 的 `eval "$(envman init zsh)"`，PowerShell 的 `envman init powershell | Out-String | Invoke-Expression`）。
如果 PowerShell 提示脚本被禁止运行：`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。

### Linux / 开发

```sh
sh install.sh               # 或者：pip install -e '.[ai]'
eval "$(envman init bash)"  # 加到 ~/.bashrc（fish: envman init fish | source）
envman doctor               # 检查平台、配置目录、AI 与 shell 设置
```

## 各平台支持

| 功能 | Linux | macOS | Windows |
|---|---|---|---|
| 环境切换 | bash / zsh / fish | zsh / bash / fish | PowerShell 7 / Windows PowerShell 5.1 |
| 配置目录 | `~/.config/envman` | `~/.config/envman` | `%APPDATA%\envman` |
| 安装软件 `--source` | apt, flatpak, snap, brew | brew, cask（图形应用）, mas（App Store） | winget, scoop, choco |
| 已装软件清单 | apt, brew, flatpak, snap | /Applications 应用, brew, mas | 「应用和功能」里的程序（注册表）, scoop, choco |
| 开机自启管理 | systemd 服务 | launchd agent/daemon、登录项 | 启动应用（与任务管理器同一开关）、Windows 服务 |
| 应用隐私权限 | flatpak 覆盖、snap 接口 | 查看 TCC 权限、撤销（`reset Camera`）、打开设置页 | 摄像头/麦克风/定位等：`allow` / `deny` |
| 文件权限 | chmod | chmod | icacls（仅本人可访问） |
| 优化任务 | 包缓存、journal、fstrim、swappiness… | 刷新 DNS、释放内存、精简 Time Machine 本地快照、重建 Spotlight、mas 升级 | 清理 %TEMP%、刷新 DNS、DISM 组件清理、优化驱动器、关闭休眠、scoop 清理、winget 全部升级 |
| 受保护路径 | /etc、/usr、/boot… | /System、/Library、/usr、/private… | C:\Windows、Program Files、ProgramData… |

macOS 不允许程序直接授予隐私权限（摄像头、完全磁盘访问等），envman 只能撤销或帮你打开对应设置页；
读取 TCC 权限列表需要给终端「完全磁盘访问权限」。Windows 上修改 Windows 服务、HKLM 启动项和部分优化任务需要“以管理员身份运行”终端。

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
- **自动批准限制**：`envman ai --yes` 仅自动批准 `write` 类动作；`system` 类动作仍须交互确认（策略明确设置为 `allow` 的除外）。
- **受保护路径**：系统目录（/etc、/usr…）、家目录本身、`~/.ssh`、`~/.gnupg`、envman 自身数据，以及你添加的路径，任何情况下不会被删除或改权限；疑似密钥文件（`.env`、`*.pem`、`id_rsa`…）AI 不可读取。
- **可撤销**：删除 = 移入 envman 回收站（`envman file untrash <id>` 恢复）；备份只允许恢复到不存在的新目录（有目标目录时会拒绝覆盖）；PATH 退出后恢复激活前的快照。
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

# 软件
envman app list python                   # 跨来源搜索已装软件
envman app install htop --source apt
envman app perms org.mozilla.firefox --source flatpak
envman app perm-set org.mozilla.firefox --nofilesystem=home --source flatpak
envman app perm-set spotify disconnect spotify:camera --source snap

# macOS
envman app install visual-studio-code --source cask
envman app install 497799835 --source mas          # App Store 应用 id
envman app perms Zoom --source apps                # 查看隐私权限（需完全磁盘访问）
envman app perm-set Zoom reset Camera --source apps
envman sys service loginitem:Dropbox off
envman sys optimize flush-dns

# Windows（PowerShell）
envman app install Git.Git --source winget
envman app list zoom --source programs
envman app perm-set Zoom.exe deny webcam --source programs
envman sys service startup:Spotify off             # 与任务管理器“启动应用”同一开关
envman sys optimize temp-clean

# AI 工具权限（Claude Code / Codex 可直接编辑，其它工具给出配置位置）
envman aitools scan                      # 检测 AI 工具 + 当前 shell 暴露了哪些 API Key 变量
envman aitools show claude-code
envman aitools rule deny 'Bash(rm:*)'    # 写入 ~/.claude/settings.json（自动备份原文件）
envman aitools mode plan
envman aitools codex sandbox_mode workspace-write
```

## 原理

子进程无法修改父 shell 的环境，所以 `envman use` 把 `export/unset` 代码打印到 stdout，由 `envman init` 生成的 shell 函数 `eval`。envman 用 `ENVMAN_ACTIVE / ENVMAN_VARS / ENVMAN_PATH / ENVMAN_ORIG_*` 记录自己改过什么，从而可以精确还原。

## 开发与发布

- CI（`.github/workflows/ci.yml`）在 Linux / macOS / Windows 上跑测试，并在真实的 bash、zsh、PowerShell 7、Windows PowerShell 5.1 里验证环境切换，验证两个安装脚本，构建三个平台的独立程序。
- 发布：把 `pyproject.toml` 的版本改好后推送标签 `v0.2.0`，`release.yml` 会构建 macOS（Apple 芯片/Intel）和 Windows 的独立程序，生成 Homebrew formula（`envman.rb`）和 Scoop manifest（`envman.json`）一起放进 GitHub Release。

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

新增包管理器：在 `src/envman/providers.py` 里继承 `Provider`，实现命令构造与版本查询，并加入 `PROVIDERS`。
新增 AI 动作：在 `src/envman/ai/actions.py` 用 `action(name, risk, description, params, required)` 注册。

| 模块 | 作用 |
|---|---|
| `config.py` / `shell.py` | 环境 profile 加载与 shell 切换（含 PowerShell） |
| `platforms/` | 各操作系统后端：`linux.py`、`macos.py`、`windows.py`（服务、优化任务、软件、权限、受保护路径） |
| `providers.py` / `tools.py` | 包管理器后端、开发工具生命周期 |
| `policy.py` | 权限策略、受保护路径、审计日志 |
| `files.py` | 备份、回收站、垃圾扫描、文件权限 |
| `system.py` | 系统信息、服务、分析与优化任务 |
| `apps.py` | 已装软件清单、系统软件装卸、应用沙箱权限 |
| `aitools.py` | AI 工具检测与权限配置 |
| `ai/agent.py` / `ai/actions.py` | Claude 工具调用循环与动作注册表 |
