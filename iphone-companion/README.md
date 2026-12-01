# iPhone Companion

启动服务、安装依赖和连接 iPhone 见 [Quick Start](../README.md#quick-start)。

## 局域网 HTTPS

按 Quick Start 启动时使用 HTTP。如需 HTTPS，在项目虚拟环境安装 `cryptography>=46,<47`，运行 `python iphone-companion/setup_https.py` 生成本机证书，再启动 `python iphone-companion/server.py --host 0.0.0.0 --port 8766 --tls-cert iphone-companion/runtime/tls/server.pem --tls-key iphone-companion/runtime/tls/server.key`。可用 `--ip 地址` 补充需要访问的 IP。电脑地址变化后重新运行该脚本，使用同一个本地 CA 更新服务器证书，再重启服务。

将 `runtime/tls/public/pocketmemory-ca.cer` 传给 iPhone 并安装，在「设置 → 通用 → 关于本机 → 证书信任设置」启用 PocketMemory Local CA 的完全信任。用 `https://电脑局域网IP:8766` 登录，并更新快捷指令的接收地址。电脑上的浏览器也需要信任该 CA。证书生成脚本会输出 CA 的 SHA-256 指纹，可用于核对。

`runtime/tls` 中的私钥保留在电脑上，只分享 `public` 目录内的证书。

## iPhone 快捷指令

在 iPhone 的 Safari 登录个人账号，进入「iPhone 分享」，复制页面给出的接收地址。

1. 新建「存到 PocketMemory」快捷指令，开启「在共享表单中显示」，接收类型选择图像、PDF 和文件。
2. 添加「获取 URL 内容」，使用接收地址和 `POST` 方法。标头填 `Authorization`，值填 `Bearer 你的个人密钥`。
3. 请求体选「表单」，添加一个名为 `file` 的文件字段，值选「快捷指令输入」。
4. 在「获取 URL 内容」后添加「获取词典值」，从「URL 的内容」读取 `message`，再把词典值交给「显示通知」。保存成功后会显示「已同步到 PocketMemory」。如果用「iPhone 分享」里的图片接收地址，直接将「URL 的内容」交给「显示通知」。
5. 从照片或文件的分享菜单运行，在「记忆库」确认保存结果。分享链接或选中的文字时，接收类型选 URL 和文本，先用「获取输入中的文本」转换输入，再把结果放进表单的 `text` 文本字段。

可以在快捷指令中用「询问输入」收集来源 App，再把答案作为可选的 `source_app` 字段一起上传。网页手动上传也可以填写来源 App。来源留空时，详情显示「未提供」。

后台用 RapidOCR 运行 PaddleOCR 的 PP-OCR 模型，保存每行识别文字、置信度和位置。PDF 优先读取内嵌文字，最多对 8 个缺少可读文字的页面尝试识别内嵌图片。后台用可靠文字生成草稿。正文无法读取时，详情仍提供原件、文件名和来源 App。

如果快捷指令能取得 Todo 的稳定任务 ID，可以补充 `source_app=Todo`、`todo_id` 和 `is_completed`。JSON 使用布尔值，表单使用 `true` / `false`。同账号、同任务的完成记录可以把匹配的 Working 状态标为 inactive，并保存触发消息 ID 和接收时间。

## 个人记忆与自适应分类

个人记忆使用 v1 的存储和检索。原件和正文保存在当前账号的 SQLite 收件箱，可按关键词或语义搜索。事件和语义写入 `usermemory` 的个人图，Working 和 Procedural 保存在 `hgp/uploads`，可从「任务与流程」查看。服务启动时，也会从旧分享中已保存的分类和正文生成这些视图。

文字和 OCR 正文交给 `outputs/four-head-500` 的本地 Qwen 分类头，跟进状态沿用 v1 的 Working 分类头。低置信度结果交给 DeepSeek 复判。启动前按 Quick Start 配置 Neo4j 和 DeepSeek，并准备 `outputs/four-head-500`、`outputs/hgp3-train-2200/classifier` 和 `models/qwen3-embedding-0.6b`。缺少依赖或处理失败时，收件箱仍保留原件，可从详情重试。

**Windows PowerShell**

```powershell
& .\.venv\Scripts\python.exe -m pip install "sentence-transformers>=5.2.3,<6"
```

**macOS 终端**

```bash
./.venv/bin/python -m pip install "sentence-transformers>=5.2.3,<6"
```

在记忆详情点击「保存更正」，可以确认主标签、附加标签和跟进状态，也可以补充正文。每个账号每新增 50 条有可用正文的人工标注记忆，就在后台重训一次。同一条记忆只计一次，重训会读取其最新更正。DeepSeek 和自动分类结果不会计入。每次成功保存新权重才推进一轮，阈值沿用 HGP 的 `max(0.5, 0.9 × exp(-0.05 × 已完成轮数))`，新分类使用该账号自己的权重和阈值。

## 管理员与个人密钥

- 管理员用终端显示的 `Administrator key` 登录。密钥也保存在电脑的 `iphone-companion/runtime/access-key.txt`。
- 管理员在「用户管理」创建、停用账号或重置密钥。每个用户用自己的个人密钥登录和配置快捷指令。重置后须更新快捷指令。
- 管理员的实验图读取实验用的 `semantic` 和 `episodic` 库。 [HGP3-2200 实验指南](../docs/hgp3-2200-workflow.md)
