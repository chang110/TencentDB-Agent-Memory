# tdai-embed — OpenVINO NPU 本地 embedding 服务

`tdai-embed` 是给 `tdai-memory-core` 用的 OpenAI 兼容 embedding HTTP 服务：跑在 Windows 主机上，用 OpenVINO 在 **Intel NPU (Intel AI Boost)** 上执行 `bge-large-zh-v1.5-openvino`，输出 1024 维归一化向量。memory-core 在 WSL 的 Docker 容器里（host 网络），直接通过共享回环 `http://127.0.0.1:18099/v1` 调用它，把 L1/L0 向量写入 `vectors.db` 的 sqlite-vec 虚表（`l1_vec` / `l0_vec`），从而恢复 hybrid（BM25 + 向量）召回。

## 架构

```
DSH / Memory Proxy
        │  (对话写入 / 搜索)
        ▼
tdai-memory-core  (WSL Docker 容器 tdai-memory-core, 端口 8420)
  │  OpenAIEmbeddingService: POST {baseUrl}/embeddings
  │  Authorization: Bearer <MEMORY_EMBEDDING_API_KEY>
  │  http://127.0.0.1:18099/v1/embeddings   (host 网络容器直接走共享回环，不依赖 WLAN IP)
  ▼
tdai-embed  (Windows 进程: C:\Users\bqq_1\.tdai-embed\embed_server.py, 监听 0.0.0.0:18099)
  │  Python 标准库 ThreadingHTTPServer，无 Web 框架依赖
  ▼
OpenVINO Runtime ── Intel NPU (Intel(R) AI Boost)
  │  model.xml / model.bin / tokenizer.json
  └─ 静态 bucket 缓存: C:\Users\bqq_1\.tdai-embed\cache\
```

数据流（写入）：memory-core 的 `L0-upsert` / L1 抽取 / skill 等新数据 → 调 `/v1/embeddings` → 写入 `l1_vec` / `l0_vec`。
查询：`/v2/conversation/search` 先把 query 嵌入，再与 `l0_vec` / `l1_vec` 做余弦相似度检索（与 BM25 融合）。

### 与 Hindsight 的关系

- 本服务是**独立进程**，只复用 Hindsight 已安装的 Python venv（`C:\Users\bqq_1\.hindsight\venv\Scripts\python.exe`）和模型文件目录（`C:\Users\bqq_1\.hindsight\models\bge-large-zh-v1.5-openvino\`，含 `model.xml`、`model.bin`、`tokenizer.json`）。
- **不需要 Hindsight daemon 在运行**；停掉 Hindsight 不影响本服务。`embedctl.ps1` 只匹配命令行含 `embed_server.py` 的 python 进程，**绝不会**碰 Hindsight 的 pythonw 进程。
- 残余依赖：如果以后卸载 Hindsight 或升级时删掉上述 venv/模型目录，需要把模型目录复制到别处并重建 Python 环境（安装 `openvino`、`transformers`、`numpy`，或直接改 `-PythonExe` / `model_xml` 指向新位置）。

## 文件清单

仓库目录：`deploy/global-images/embedding-server/`

| 文件 | 作用 |
| --- | --- |
| `embed_server.py` | 服务本体：OpenVINO NPU 编码器 + OpenAI 兼容 HTTP API + `/health` |
| `config.example.json` | 配置样例，复制为 `%USERPROFILE%\.tdai-embed\config.json` 后改路径/key |
| `embedctl.ps1` | Windows 侧启停、状态、登录自启计划任务管理（UTF-8 BOM） |
| `backfill-vectors.cjs` | 在 memory-core 容器内运行的历史 L1/L0 向量回填脚本（幂等、可断点续跑） |

相关仓库改动：

| 文件 | 改动 |
| --- | --- |
| `deploy/global-images/start-memory-core.sh` | 按 `MEMORY_EMBEDDING_*` 环境变量生成 `tdai-gateway.yaml` 的 `embedding:` 段并写入容器配置；默认仍为 `provider: none`；容器使用 `--network host`（core/proxy/hub 三个脚本一致），不再需要 socat 转发容器 |
| `deploy/global-images/.env`（gitignore） | 增加 `MEMORY_EMBEDDING_*` 变量，指向本服务 |

本机部署目录：`C:\Users\bqq_1\.tdai-embed\`（`embed_server.py`、`config.json`、`embedctl.ps1`、`cache\`、`embed-server.log`、`stdout.log`、`stderr.log`）。

## 配置

本机生效配置 `C:\Users\bqq_1\.tdai-embed\config.json` 关键值：

| 键 | 本机值 | 说明 |
| --- | --- | --- |
| `host` / `port` | `0.0.0.0` / `18099` | 监听地址。`0.0.0.0` 允许 WSL/局域网访问；本机防火墙需放行或信任私有网络 |
| `model_xml` | `C:\Users\bqq_1\.hindsight\models\bge-large-zh-v1.5-openvino\model.xml` | OpenVINO IR 入口；tokenizer 默认取同目录 |
| `tokenizer_path` | `""`（可选） | 空 = `model_xml` 所在目录；AutoTokenizer 离线加载 `tokenizer.json` |
| `device` | `NPU` | OpenVINO 设备名；启动时检查 `Core().available_devices` 是否包含它（本机为 CPU/GPU.0/GPU.1/NPU） |
| `buckets` | `[128, 512]` | 静态序列长度桶；按输入 token 数选最小满足的桶，不足补 pad |
| `max_tokens` | `512` | 单条最大 token；超过截断（只编码前 512 token） |
| `pooling` | `cls` | `cls` 取首 token hidden state；也可配 `mean`（未在本机验证） |
| `normalize` | `true` | L2 归一化后输出（范数 = 1.0） |
| `cache_dir` | `C:\Users\bqq_1\.tdai-embed\cache` | OpenVINO 模型编译缓存；命中时启动约 6.5–13.5s，冷启动（无缓存）约 88.5s；缓存约 1.3GB |
| `api_key` | `sk-tdai-local-embed`（示例值，本机用它） | 设置后除 `/health` 外所有接口要求 `Authorization: Bearer <key>`；必须与 `.env` 的 `MEMORY_EMBEDDING_API_KEY` 一致 |
| `model_name` | `bge-large-zh-v1.5-openvino` | 响应中回显的模型名；请求里的 `model` 字段不参与选择 |
| `log_file` | `C:\Users\bqq_1\.tdai-embed\embed-server.log` | 轮转日志（5MB × 3）；同时输出到 stderr |
| `max_body_bytes` | `33554432`（32MB，默认） | 请求体上限，超过返回 413 |
| `max_inputs` | `2048`（默认） | 单次请求文本条数上限，超过返回 400 |

环境变量覆盖（可选）：`EMBED_HOST`、`EMBED_PORT`、`EMBED_MODEL_XML`、`EMBED_TOKENIZER_PATH`、`EMBED_DEVICE`、`EMBED_BUCKETS`（如 `128,256,512`）、`EMBED_MAX_TOKENS`、`EMBED_POOLING`、`EMBED_NORMALIZE`、`EMBED_CACHE_DIR`、`EMBED_API_KEY`、`EMBED_MODEL_NAME`、`EMBED_LOG_FILE`。命令行参数：`--config`、`--host`、`--port`、`--api-key`、`--device`、`--log-file`、`--cache-dir`、`--model-xml`。

## 部署与启停（Windows）

前置：Intel NPU 驱动已装好，venv 中已安装 `openvino`（本机 2026.5.1）、`transformers`、`numpy`；模型目录存在。首次部署：

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.tdai-embed\cache" | Out-Null
Copy-Item embed_server.py, embedctl.ps1, config.example.json "$env:USERPROFILE\.tdai-embed\"
Copy-Item "$env:USERPROFILE\.tdai-embed\config.example.json" "$env:USERPROFILE\.tdai-embed\config.json"
# 编辑 config.json：替换 <you>、api_key、路径；确认 api_key 与 memory-core 的 MEMORY_EMBEDDING_API_KEY 一致
```

日常管理（`embedctl.ps1`，默认 `-DeployDir "$env:USERPROFILE\.tdai-embed"`，`-PythonExe` 默认 `"$env:USERPROFILE\.hindsight\venv\Scripts\python.exe"`）：

```powershell
$ctl = "$env:USERPROFILE\.tdai-embed\embedctl.ps1"
& $ctl status          # 进程 + /health
& $ctl start           # 后台无窗口启动，等待 /health ready（-WaitSeconds 默认 150）
& $ctl stop            # 只停 embed_server.py 进程
& $ctl restart         # stop + start
& $ctl install-task    # 注册当前用户登录自启计划任务 tdai-embed
& $ctl task-status     # 计划任务状态 / LastTaskResult
& $ctl uninstall-task  # 删除计划任务（不会 kill 正在运行的进程）
Start-ScheduledTask -TaskName tdai-embed   # 立即通过计划任务拉起
```

已注册的计划任务（本机已安装并验证）：名称 `tdai-embed`，触发 `AtLogOn`（用户 `BQQ_110\bqq_1`），动作 `C:\Users\bqq_1\.hindsight\venv\Scripts\pythonw.exe "C:\Users\bqq_1\.tdai-embed\embed_server.py" --config "C:\Users\bqq_1\.tdai-embed\config.json"`（`install-task` 自动改用同目录 `pythonw.exe` 以避免登录时弹出控制台窗口；不存在时回退 `-PythonExe`；手动 `start` 仍用 `python.exe` 隐藏启动），工作目录 `C:\Users\bqq_1\.tdai-embed`，隐藏窗口，失败 1 分钟后最多重试 3 次，`ExecutionTimeLimit=0`（不自动结束），登录类型 Interactive / Limited。`LastTaskResult`：`267009`（0x41301 正在运行）、`267011`（0x41303 尚未运行）、`0` 正常结束；任务计划程序里也可看 `tdai-embed`。注意：该任务在「登录时」拉起；刚注册完不会自动立刻运行，需要 `Start-ScheduledTask` 或下次登录。若希望开机未登录也跑，可改用 `-LogonType ServiceAccount` 等方式（当前未用，涉及凭据授权）。

计划任务属于当前用户会话：注销/睡眠恢复后如发现服务不在，可 `embedctl start` 或重新 `Start-ScheduledTask`；日志在部署目录。

## API（OpenAI 兼容）

### GET /health（免鉴权）
```json
{"status":"ok","ready":true,"model":"bge-large-zh-v1.5-openvino","dimensions":1024,"device":"NPU","backend":"openvino","buckets":[128,512],"max_tokens":512,"pooling":"cls","normalize":true,"uptime_s":123.4}
```
加载中返回 `503 {"status":"loading","ready":false,...}`；加载失败 `503 {"status":"error",...}`。`/healthz`、`/v1/health` 同义。

### GET /v1/models（需 Bearer）
返回 OpenAI list 形状，仅含本服务模型（`id` = `model_name`，`owned_by` 等）。`/models` 同义。

### POST /v1/embeddings（需 Bearer；`/embeddings` 同义）
请求头 `Content-Type: application/json`（必须带 `Content-Length`，不支持 chunked）。请求体：

```json
{"input": ["我喜欢喝美式咖啡", "cat sat on mat"], "model": "bge-large-zh-v1.5-openvino", "dimensions": 1024, "encoding_format": "float"}
```

- `input`：非空字符串，或非空字符串数组（最多 2048 条）。
- `model`：可省略；任意字符串都被接受，响应里回显实际 `model_name`。
- `dimensions`：可省略；若提供必须等于 1024（bge 模型固定维度）。
- `encoding_format`：仅 `float`（默认），`base64` 不支持（400）。
- 每条文本独立编码，最多取前 512 token。响应按 `index` 对应输入顺序：

```json
{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.0123, -0.0045, ...]}],"model":"bge-large-zh-v1.5-openvino","usage":{"prompt_tokens":31,"total_tokens":31}}
```

错误为 OpenAI 风格 `{"error":{"message":"...","type":"...","code":"..."}}`：`401 invalid_api_key`（缺/错 Bearer）、`400`（参数非法）、`413`（body 超过 32MB）、`503`（模型未就绪）。每个响应带 `Connection: close`。不提供 TLS，建议仅在本机/可信局域网使用。

## 性能与限制（本机实测）

- NPU 单条约 `60–250ms`（取决于长度/桶）；单次请求内多条**串行**推理（进程内 `threading.Lock`），并发 HTTP 请求会排队。合并成一个请求的多条文本可摊薄 HTTP 开销。
- 5 条短文本 ≈ 370ms；16 条 × ~130 token 约 4.1s；64 条约 14.2s。
- 历史 L0 消息（平均约 7.6K 字符）回填实测约 `5.9–6.4 条/秒`：全量 7791 条；最后一次续跑补写 5615 条用时 15m56s（5.88 条/秒），7791 条全量约 20 分钟量级。L1 54 条约 9 秒（6.08 条/秒）。
- 启动：有编译缓存约 `6.5–13.5s` 到 ready；首次无缓存约 `88.5s`（tokenizer + 两个 bucket 编译 + warmup），ready 前 `/health` 返回 loading/503。就绪前会先做一次 warmup 以确定 `dimensions=1024`。
- 语义质量抽样：`sim("我喜欢喝美式咖啡","我偏好黑咖啡")=0.7849`；`sim("咖啡","天气")=0.3121`；`sim("cat sat on mat","feline rested on rug")=0.4133`；`sim("咖啡","cat")=0.2071`。
- 长文本只编码前 512 token，超出部分不参与向量；1024 维 CLS + L2 normalize。仅支持 float 向量、固定 1024 维。模型名仅回显，不能多模型切换。
- OpenVINO 缓存 blob 约 1.3GB，位于部署目录 `cache\`，可删除（下次冷启动重建）。

## 接入 memory-core（WSL 侧）

仓库 `deploy/global-images/.env` 已加入（本机值）：

```dotenv
MEMORY_EMBEDDING_PROVIDER=openai
MEMORY_EMBEDDING_BASE_URL=http://127.0.0.1:18099/v1
MEMORY_EMBEDDING_API_KEY=sk-tdai-local-embed
MEMORY_EMBEDDING_MODEL=bge-large-zh-v1.5-openvino
MEMORY_EMBEDDING_DIMENSIONS=1024
MEMORY_EMBEDDING_SEND_DIMENSIONS=true
MEMORY_EMBEDDING_TIMEOUT_MS=120000
MEMORY_EMBEDDING_RECALL_TIMEOUT_MS=15000
MEMORY_EMBEDDING_CAPTURE_TIMEOUT_MS=300000
```

`start-memory-core.sh` 会校验 `BASE_URL` / `API_KEY` / `MODEL` / `DIMENSIONS` 四项齐全，把它们写进 `deploy/global-images/.memory-core-config/tdai-gateway.yaml` 的 `embedding:` 段（`provider`、`baseUrl`、`apiKey`、`model`、`dimensions`、`sendDimensions`、`maxInputChars`、`timeoutMs`、`recallTimeoutMs`、`captureTimeoutMs`），然后**重新创建** `tdai-memory-core` 容器并等待 healthy。不设 `MEMORY_EMBEDDING_PROVIDER` 时保持 `provider: none`（不启用向量）。容器以 `--network host` 运行（core/proxy/hub 一致），经 WSL mirrored 共享回环直达 Windows 服务；不再需要 socat 转发容器。

**应用配置的正确方式**：修改 `.env` 后在 WSL 执行

```bash
cd /root/project/TencentDB-Agent-Memory/deploy/global-images
./start-memory-core.sh
```

**绝对不要用 `docker restart` 让配置生效**——它不会重新生成 `tdai-gateway.yaml`，也不读新 `.env`，且历史上曾引发事故。`start-memory-core.sh` 会重建容器（`/data/tdai-memory` 在命名卷 `tdai-memory-core-data` 中，数据保留），重建期间 core/proxy 短暂不可用（秒级到十几秒）。同理，轮换 embedding key 时：先改 `C:\Users\bqq_1\.tdai-embed\config.json` 并 `embedctl restart`（或同步改环境变量），立即改 `.env` 的 `MEMORY_EMBEDDING_API_KEY` 并重跑 `start-memory-core.sh`，两边保持一致。

重建后验证（容器日志）：

```bash
docker logs --tail 80 tdai-memory-core | grep -E 'embedding|Store created|Initialized' 
# 期望看到:
#   Using remote embedding (provider=openai, model=bge-large-zh-v1.5-openvino)
#   Store created: backend=sqlite, dbPath=/data/tdai-memory/vectors.db, dimensions=1024, embedding=enabled, bm25=enabled
#   Initialized (dimensions=1024)
curl -fsS http://127.0.0.1:8420/health
curl -fsS http://127.0.0.1:18099/health   # host 网络容器内 node fetch 同样走 127.0.0.1:18099
```

数据库口径：`/data/tdai-memory/vectors.db` 中 `embedding_meta` 记录 `key=embedding_provider_info → {"provider":"openai","model":"bge-large-zh-v1.5-openvino","dimensions":1024}`；向量表为 `vec0` 虚表 `l0_vec` / `l1_vec` / `skill_vec`。node:sqlite 不加载 sqlite-vec 时不能直接 count 虚表，可以数对应影子表 `l0_vec_rowids` / `l1_vec_rowids` / `skill_vec_rowids`。若换模型或维度，需按项目方式重建/重嵌向量表，不能与旧 1024 维向量混用。

端到端自检（2026-12-18 已通过并清理）：向 `http://127.0.0.1:8420/v2/conversation/add` 写入一条 assistant 自检消息（`role: assistant` 避免触发 L1 抽取）→ `l0_vec_rowids=1`、core 日志 `[L0-upsert] ... embeddingDims=1024, embeddingNorm=1.0000`、embed-server 日志 `POST /v1/embeddings 200`；用中文 query `我平时喜欢喝哪种咖啡，用什么写代码？` 走 `/v2/conversation/search` 命中该英文自检记录（`score=0.5476774573326111`，无明显词面重叠，证明语义向量召回生效；2026-12-18 切换到固定地址链路后复测通过）；随后 `/v2/conversation/delete` 删除测试消息，各表恢复原行数。

## 历史数据回填（backfill-vectors.cjs）

切换 provider 后 memory-core **只对新写入的数据自动生成向量**；仓库内 `needsReindex` / `reindexAll` 没有调用入口，因此旧 `l1_records` / `l0_conversations` 在 `l1_vec` / `l0_vec` 里没有向量。回填脚本在容器内直接读 `vectors.db`，只挑「非空文本且影子表无对应 id」的行，分批调用 tdai-embed 后写回：`l1_vec(record_id, embedding, updated_time)`、`l0_vec(record_id, embedding, recorded_at)`；不改主表、不动已有向量，每批一个 `BEGIN IMMEDIATE … COMMIT` 事务，支持网络/超时/5xx/429 自动重试（默认重试 5 次，退避 1→2→4…秒；其它 4xx 鉴权/参数错误不重试）、SQLITE_BUSY 重试与断点续跑（重新运行只补仍缺失的）。已提交批次落盘，中途被杀不会丢已提交批次。注：本次实测中曾在 tdai-embed 验证重启时中断过一次运行（当时脚本对 `fetch failed` 的默认可重试判断有缺陷，已修复为网络/超时错误默认重试；修复后未再做中断注入测试），重新运行后从已提交的 2176 条继续补齐 5615 条完成。回填前 L1 缺失 54、L0 缺失 7791（无空文本）；21 条 skills 的 `skill_vec` 未回填（当前 memory-core 的 skill 检索即使 hybrid 也只走 BM25，向量不参与，回填无收益）。

```bash
cd /root/project/TencentDB-Agent-Memory/deploy/global-images
set -a; . ./.env; set +a
docker cp embedding-server/backfill-vectors.cjs tdai-memory-core:/tmp/backfill-vectors.cjs
# 只看缺口：
docker exec -e EMBED_API_KEY="$MEMORY_EMBEDDING_API_KEY" tdai-memory-core \
  node --no-warnings /tmp/backfill-vectors.cjs --status
# 前台回填（约 20 分钟；Ctrl-C 会在当前批次后停止并已提交完成批次）：
docker exec -e EMBED_API_KEY="$MEMORY_EMBEDDING_API_KEY" tdai-memory-core \
  node --no-warnings /tmp/backfill-vectors.cjs
```

后台运行并看日志（容器重建后 `/tmp` 会清空，需要重新 `docker cp`；已写入向量在卷里保留，重跑自动续跑）：

```bash
docker exec -d -e EMBED_API_KEY="$MEMORY_EMBEDDING_API_KEY" tdai-memory-core \
  sh -c 'node --no-warnings /tmp/backfill-vectors.cjs > /tmp/backfill.log 2>&1; echo $? > /tmp/backfill.exit'
docker exec tdai-memory-core tail -n 20 /tmp/backfill.log
docker exec tdai-memory-core sh -c 'cat /tmp/backfill.exit 2>/dev/null || echo RUNNING'
```

脚本环境变量：`EMBED_DB`（默认 `/data/tdai-memory/vectors.db`）、`EMBED_URL`（默认 `http://127.0.0.1:18099/v1/embeddings`）、`EMBED_HEALTH_URL`（默认 `EMBED_URL` 同源 `/health`）、`EMBED_API_KEY`（必填，Bearer；缺失会 401）、`EMBED_MODEL`（默认 `bge-large-zh-v1.5-openvino`，仅随请求发送）、`EMBED_BATCH`（默认 16）、`EMBED_DIMENSIONS`（默认 1024）、`EMBED_MAX_RETRIES`（默认 5）、`EMBED_TIMEOUT_MS`（默认 300000）、`EMBED_ONLY`（`all` | `l1` | `l0`）。运行前会请求 `/health` 确认 ready 且维度一致。回填会与 core 的正常写入/查询共享 `vectors.db` 单写者锁，脚本按批短暂持锁并带 15s busy_timeout + 重试；实测期间 core 正常服务。建议低峰执行，不要同时跑两个回填实例。

## 故障排查

| 现象 | 排查 |
| --- | --- |
| `/health` 无响应/503 | 看 `C:\Users\bqq_1\.tdai-embed\embed-server.log`、`stderr.log`；`embedctl.ps1 status`；首次冷启动等 ~90s；确认 18099 未被其它进程占用 |
| Windows 本机能访问，容器不通 | 容器已是 host 网络：确认 Windows 侧 tdai-embed /health 正常，再在容器内用 node fetch 检查 `http://127.0.0.1:18099/health`。注意容器/WSL 的 curl 可能受 HTTP_PROXY 环境变量影响而假性失败，以 core 日志或容器内 node fetch 为准。**不要**把 Windows WLAN IP 写进配置（DHCP 会变，2026-12-18 曾因此导致 mem:help 无响应）；统一用 `127.0.0.1` 回环 |
| core 日志 remote embedding disabled / timeout | 核对 `.env` 四项齐全、`.memory-core-config/tdai-gateway.yaml` 的 `embedding:` 段；确认是重跑 `start-memory-core.sh` 而不是 `docker restart` |
| `/v1/embeddings` 返回 401 | 请求 Bearer 与 `config.json` 的 `api_key` 不一致；或 .env 里 `MEMORY_EMBEDDING_API_KEY` 未更新、未重建 core |
| 回填一直 401/连不上 | 检查传给容器的 `EMBED_API_KEY` 与 `config.json`；容器内先用 node fetch 检查 `http://127.0.0.1:18099/health`（容器 curl 受代理环境变量影响可能误报） |
| 搜索无向量命中 | 确认 `l0_vec_rowids` / `l1_vec_rowids` 行数；旧数据是否回填完成；看 embed-server 日志是否有来自 127.0.0.1 的 POST 200 |
| 想停服务换模型 | `embedctl stop` 只停 tdai-embed；Hindsight 的 pythonw 不受影响。换模型需同步改 memory-core 的 MODEL/DIMENSIONS，并重建向量表、重跑回填 |

## 验证记录（2026-12-18）

- 服务：`GET http://127.0.0.1:18099/health`（Windows / WSL / 容器内均走共享回环）`200`，`ready:true`、`dimensions:1024`、`device:"NPU"`、`buckets:[128,512]`；无 key `401`。
- 计划任务：`install-task` 注册成功；`embedctl stop` 后 `Start-ScheduledTask -Name tdai-embed` 拉起（最终版任务动作为 `pythonw.exe`，无控制台窗口），实测约 `6.5–13.5s` ready，进程由计划任务启动，Hindsight 进程未被操作。
- memory-core：重跑 `start-memory-core.sh` 重建为 healthy，日志确认 `Using remote embedding` 与 `Initialized (dimensions=1024)`；新增 `l1_vec` / `l0_vec` / `skill_vec` 及影子表，`embedding_meta` 写入 openai/1024。
- 端到端自检写入、向量召回、删除清理全部通过（见上）。
- 历史回填最终全部完成（exit 0）：L1 54/54（约 9s，6.08 条/s）；L0 7791/7791（最后一次续跑补写 5615 条，5.88 条/s，15m56s；此前已提交 2176 条）。`/tmp/backfill.log` 共 359 行、ERROR=0；2 条 WARN 是短暂 `fetch failed`，1 秒后重试成功。
- 最终数据库校验（加载 sqlite-vec 后直接查询虚表）：`l1_vec=54`（`l1_records=54`）、`l0_vec=7791`（`l0_conversations=7791`）、`skill_vec=0`（`skills=21`，设计上不回填）；`embedding_meta` 为 `{"provider":"openai","model":"bge-large-zh-v1.5-openvino","dimensions":1024}`。`vectors.db` 约 306.9 MB。校验时 core `/health` 返回 200、tdai-embed `/health` 为 ready（device NPU、dimensions 1024）。
- 说明：本机 sqlite-vec 未提供 `vector_dims` / `vector_norm` SQL 函数，因此未用 SQL 做范数抽检；1024 维与归一化由服务响应及端到端写入验证覆盖。
- **2026-12-18 固定地址改造（DHCP 故障修复）**：WLAN IP 由 10.2.10.62 变为 192.168.1.25 导致 DSH 与 memory-core 写死的旧 IP 全部超时（`mem:help` 无响应）。已改为：DSH `cordis.patch.yml` baseURL `http://127.0.0.1:8096/dsh/default`（Windows 回环）；memory-core embedding 先临时走 `http://172.21.0.1:18098/v1`（经 `tdai-embed-fwd`），随后进一步简化为 host 网络（见下条）。重跑 `start-memory-core.sh` 后复测：Windows 经 `127.0.0.1:8096` POST `/dsh/default/v1/messages` 返回 200 SSE，proxy 日志确认 session-init、记忆注入、L0 写入生效；embedding 端到端写入→中文查询命中（score=0.5477）→删除清理通过，测试数据已清理，向量计数回到基线（l0 7791/7791、l1 54/54）。注意 proxy 的 `credit.report` 阶段有 `fetch failed` 报错，属计费上报旁路，不影响对话与记忆链路。
- **2026-12-18 host 网络简化**：`tdai-memory-core` / `tdai-proxy` / `tdai-memory-hub` 三个容器改用 `--network host`，互访与 Windows 服务全部走 `127.0.0.1`（8420 core、8096 proxy、8080 LLM 网关、18099 tdai-embed）；删除 `tdai-gw-fwd` / `tdai-embed-fwd` 两个 socat 转发容器；`start-memory-core.sh` 不再创建转发器。重建后验证：三容器 healthy、proxy→core 200、hub→core 200、core→18099/8080/8420 全 200、KS 8424 200、Windows 经 `127.0.0.1:8096` DSH 路由 200、embedding 端到端（写入→中文查询命中 score=0.5661→删除清理）通过。
