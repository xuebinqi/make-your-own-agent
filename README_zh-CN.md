# 🧠 Make Your Own Agent（打造你自己的 Agent）

欢迎！👋 本 workshop 将带你一步步构建自己的 **AI 编程助手**——从一个基础聊天机器人开始，逐步添加读文件、执行 Shell 命令、代码搜索等强大工具。

你不需要是 AI 专家，跟着教程一步步搭建即可！

🌐 **想深入了解？** 推荐阅读这篇博客：[ghuntley.com/agent](https://ghuntley.com/agent/)

**[English](README.md) | 简体中文**

---

## 🎯 你将学到什么

完成本 workshop 后，你将理解如何：

- ✅ 连接 Anthropic Claude API
- ✅ 构建一个简单的 AI 聊天机器人
- ✅ 添加工具：读文件、编辑代码、执行命令
- ✅ 处理工具调用请求与错误
- ✅ 构建一个越用越聪明的 Agent

---

## 🛠️ 我们要构建什么

你将构建 6 个版本的编程助手，每个版本增加更多能力：

1. **基础聊天**——与 Claude 对话
2. **文件读取**——读取代码文件
3. **文件浏览**——列出目录中的文件
4. **命令执行**——运行 Shell 命令
5. **文件编辑**——修改文件
6. **代码搜索**——用正则模式搜索代码库

```mermaid
graph LR
    subgraph "应用演进"
        A[chat.go<br/>基础聊天] --> B[read.go<br/>+ 文件读取]
        B --> C[list_files.go<br/>+ 目录列表]
        C --> D[bash_tool.go<br/>+ Shell 命令]
        D --> E[edit_tool.go<br/>+ 文件编辑]
        E --> F[code_search_tool.go<br/>+ 代码搜索]
    end

    subgraph "工具能力"
        G[无工具] --> H[read_file]
        H --> I[read_file<br/>list_files]
        I --> J[read_file<br/>list_files<br/>bash]
        J --> K[read_file<br/>list_files<br/>bash<br/>edit_file]
        K --> L[read_file<br/>list_files<br/>bash<br/>code_search]
    end

    A -.-> G
    B -.-> H
    C -.-> I
    D -.-> J
    E -.-> K
    F -.-> L
```

最终，你将得到一个强大的本地开发助手！

---

## 🧱 工作原理（架构）

每个 Agent 的工作流程如下：

1. 等待你的输入
2. 发送给 Claude
3. Claude 可能直接回复，或请求调用某个工具
4. Agent 执行该工具（例如读取文件）
5. 把结果回传给 Claude
6. Claude 给出最终答案

我们称之为**事件循环（event loop）**——它是 Agent 的心跳。

```mermaid
graph TB
    subgraph "Agent 架构"
        A[Agent] --> B[Anthropic 客户端]
        A --> C[工具注册表]
        A --> D[getUserMessage 函数]
        A --> E[详细日志]
    end

    subgraph "共享事件循环"
        F[开始聊天会话] --> G[获取用户输入]
        G --> H{输入为空?}
        H -->|是| G
        H -->|否| I[加入对话]
        I --> J[runInference]
        J --> K[Claude 响应]
        K --> L{调用工具?}
        L -->|否| M[显示文本]
        L -->|是| N[执行工具]
        N --> O[收集结果]
        O --> P[将结果发回 Claude]
        P --> J
        M --> G
    end

    subgraph "工具执行循环"
        N --> Q[按名称查找工具]
        Q --> R[执行工具函数]
        R --> S[捕获结果/错误]
        S --> T[加入工具结果]
        T --> U{还有更多工具?}
        U -->|是| Q
        U -->|否| O
    end
```

## 🚀 快速开始

### ✅ 前置条件

* Go 1.24.2+ 或 [devenv](https://devenv.sh/)（推荐，一键配置环境）
* 一个 [Anthropic API Key](https://www.anthropic.com/product/claude)

### 🔧 配置环境

**方式一：推荐（使用 devenv）**

```bash
devenv shell  # 加载所需的一切
```

**方式二：手动配置**

```bash
# 确认已安装 Go
go mod tidy
```

### 🔐 配置 API Key

```bash
export ANTHROPIC_API_KEY="你的-api-key"
```

---

## 💾 会话持久化

对话以追加式 JSONL 文件保存在 `sessions/` 目录下（一行一个事件，已加入 .gitignore）：

```bash
go run ./cmd/agent                 # 新建一个会话文件
go run ./cmd/agent -continue       # 恢复最近一次会话
go run ./cmd/agent -session sessions/session-20260101-000000-abc123.jsonl
go run ./cmd/agent -http :8080 -continue   # Web 模式，恢复最近会话
```

压缩和 `/clear` 以事件形式记录（绝不重写历史），恢复的对话保持一致；崩溃最多损坏最后一行，加载时自动跳过。

### 🗂️ 多会话 Web UI

Web 模式（`-http :8080`）下，侧边栏列出历史会话：每次刷新默认开启新对话，点击历史条目即可切换并继续。不同会话之间**并行执行、互不干扰**——一个会话的回合不会阻塞另一个。

```bash
go run ./cmd/agent -http :8080   # 打开 http://localhost:8080
```

---

## 🏁 从基础开始

### 1. `chat.go`——基础聊天

一个与 Claude 对话的简单聊天机器人。

```bash
go run chat.go
```

* ➡️ 试试："Hello!"
* ➡️ 加 `--verbose` 查看详细日志

---

## 🛠️ 逐步添加工具

### 2. `read.go`——读取文件

现在 Claude 可以读取你电脑上的文件了。

```bash
go run read.go
```

* ➡️ 试试："Read fizzbuzz.js"

---

### 3. `list_files.go`——浏览目录

让 Claude 查看你的目录结构。

```bash
go run list_files.go
```

* ➡️ 试试："List all files in this folder"
* ➡️ 试试："What's in fizzbuzz.js?"

---

### 4. `bash_tool.go`——执行 Shell 命令

允许 Claude 运行安全的终端命令。

```bash
go run bash_tool.go
```

* ➡️ 试试："Run git status"
* ➡️ 试试："List all .go files using bash"

---

### 5. `edit_tool.go`——编辑文件

Claude 现在可以**修改代码**、创建文件、做出变更了。

```bash
go run edit_tool.go
```

* ➡️ 试试："Create a Python hello world script"
* ➡️ 试试："Add a comment to the top of fizzbuzz.js"

---

### 6. `code_search_tool.go`——搜索代码

使用模式搜索（基于 [ripgrep](https://github.com/BurntSushi/ripgrep)）。

```bash
go run code_search_tool.go
```

* ➡️ 试试："Find all function definitions in Go files"
* ➡️ 试试："Search for TODO comments"

---

## 🧪 示例文件（已包含）

1. `fizzbuzz.js`：用于练习文件读取与编辑
2. `riddle.txt`：一个有趣的探索用文本文件
3. `AGENT.md`：项目环境说明

---

## 🐞 故障排查

**API Key 不生效？**

* 确认已导出：`echo $ANTHROPIC_API_KEY`
* 在 [Anthropic 控制台](https://www.anthropic.com)检查配额

**Go 报错？**

* 运行 `go mod tidy`
* 确认使用 Go 1.24.2 或更高版本

**工具报错？**

* 使用 `--verbose` 查看完整错误日志
* 检查文件路径和权限

**环境问题？**

* 使用 `devenv shell` 避免配置问题

---

## 💡 工具的工作原理（底层机制）

工具就像插件，你需要定义：

* **名称**（如 `read_file`）
* **输入 Schema**（它需要哪些信息）
* **函数**（它做什么）

Go 中的工具定义示例：

```go
var ToolDefinition = ToolDefinition{
    Name:        "read_file",
    Description: "Reads the contents of a file",
    InputSchema: GenerateSchema[ReadFileInput](),
    Function:    ReadFile,
}
```

Schema 通过 Go 结构体生成——定义和复用都很简单。

---

## 🧭 Workshop 路线：边构建边学习

| 阶段 | 学习重点                                  |
| ---- | ----------------------------------------- |
| **1** | `chat.go`：API 集成与响应处理             |
| **2** | `read.go`：工具系统、Schema 生成          |
| **3** | `list_files.go`：多工具、文件系统         |
| **4** | `bash_tool.go`：Shell 执行、错误捕获      |
| **5** | `edit_tool.go`：文件编辑、安全检查        |
| **6** | `code_search_tool.go`：模式搜索、ripgrep  |

---

## 🛠️ 开发环境（可选）

如果你使用 [`devenv`](https://devenv.sh/)，它提供：

* Go、Node、Python、Rust、.NET
* Git 及其他开发工具

```bash
devenv shell   # 加载所有工具
devenv test    # 运行检查
hello          # 问候脚本
```

---

## 🚀 接下来做什么？

完成 workshop 后，可以尝试构建：

* 自定义工具（如 API 调用器、网页爬虫）
* 工具链（按顺序执行一系列工具）
* 记忆功能（跨会话记住信息）
* Agent 的 Web UI
* 与其他 AI 模型的集成

---

## 📦 总结

本 workshop 帮你：

* 理解 Agent 架构
* 学会构建智能助手
* 逐步扩展能力
* 练习 Claude 与 Go 的结合使用

---

祝你玩得开心，构建出属于自己的 AI 工具！💻✨

如有问题或想法，欢迎 fork 本仓库、提 issue，或与社区交流！
