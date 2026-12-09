# envman Desktop 预览版

这是 envman CLI 的桌面入口。支持 Windows x64 和使用 Apple 芯片（M 系列、arm64）的 Mac；目前没有 Intel Mac 安装包。

1. 点击「创建示例」，或点「新建」定义一个环境变量。已有 envman TOML 环境会自动列出。
2. 选择项目文件夹，点击「预览并打开新终端」，核对目录和配置后确认。变量只在新终端里生效，关掉它就回到原来的环境。不修改启动配置，不自动安装 profile 中的工具。
3. 可选：填入你的 OpenAI API Key 和账户可用、支持结构化输出的模型 ID，再发问题。API 按你的平台账户计费，和 ChatGPT 订阅不是同一件事。Key 只留在本次进程内，不写入配置、不随子终端传递。请不要把任何密码或密钥写进普通环境配置或问题里。

## 运行边界
参考 [Codex 的公开 Harness 设计](https://developers.openai.com/blog/codex-as-a-platform) 分开界面、会话、工具边界和审批，但没有复用 Codex 推理引擎。这一版 AI 支持问答和建议打开一个已存在的环境，不支持任意命令、读写工作区、联网探索、改代码或后台自主执行。请求只包含主动输入的问题、短对话和 profile 名称，不自动上传目录、环境变量值或项目文件。每次动作都由用户在本机确认。网络超时不会触发重试，也不会执行动作。

## 安装
在私有仓库〔Actions → desktop-preview〕中下载你平台的产物并解压外层 ZIP。Windows 运行 Setup（当前用户安装，不需要管理员权限）；Mac 打开 DMG 把应用拖到 Applications。这是内部预览，没有 Windows 发行者签名或 Apple Developer ID 公证，请只从你确认可信的构建下载。如果系统拦截，不要关闭系统保护。最终公开版需要签名及 macOS 公证。

## 开发验证
```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_desktop.py -v
PYTHONPATH=src python -m envman.desktop
```

构建流程还会打开、关闭打包后的 GUI 做启动检查，并检查 Mac 二进制为 arm64。真实 API 调用需要用户自己的 API Key，持续集成只使用模拟响应。
