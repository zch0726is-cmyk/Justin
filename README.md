# envman

管理**不同系统环境之间的切换**，以及**工具的安装 / 更新 / 卸载**的命令行工具。零依赖，仅需 Python ≥ 3.11。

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
└── state.json        # 自动生成：已安装工具记录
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

## 原理

子进程无法修改父 shell 的环境，所以 `envman use` 把 `export/unset` 代码打印到 stdout，由 `envman init` 生成的 shell 函数 `eval`。envman 用 `ENVMAN_ACTIVE / ENVMAN_VARS / ENVMAN_PATH / ENVMAN_ORIG_*` 记录自己改过什么，从而可以精确还原。

## 开发

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

新增包管理器：在 `src/envman/providers.py` 里继承 `Provider`，实现命令构造与版本查询，并加入 `PROVIDERS`。
