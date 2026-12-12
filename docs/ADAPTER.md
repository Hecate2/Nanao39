# 适配器

外部程序有两种接入方式。

## 一、JSON 行协议（stdin/stdout）

```bash
./target/release/junqi-cli adapter
```

每行一个请求，每行一个回复。请求都有 `id`（任意值，会原样返回）和 `cmd`。
回复是 `{"id":..,"ok":true,"data":..}` 或 `{"id":..,"ok":false,"error":".."}`。

| cmd | 参数 | 返回 |
| --- | --- | --- |
| `new` | `map`: `four`/`two`；`vis`: `dark`/`ally`/`all`；`seats`: 4 个布尔 | 棋盘信息 |
| `gen_layout` | `seat`, `style`(0-2), `seed` | `[[node,code],...]` 共 25 对 |
| `set_layout` | `seat`, `layout` | 已放置数量 |
| `legal` | `seat` | `[[from,to],...]` |
| `move` | `seat`, `from`, `to` | `result` + 新状态 |
| `genmove` | `seat`, `bot`: `random`/`greedy`/`pimc1`/`pimc2`/`pimc3`/`mcts` | 走法与耗时 |
| `advice` | 同 `genmove` | 同上（建议模式下用） |
| `state` | `viewer` | 该视角能看到的状态 |
| `eval` | `team` | 评估分 |
| `quit` | — | 结束 |

`state` 的字段：`map, status(playing/draw/over), winner, turn, ply,
nodes[{id,c,o}], legal[[from,to]], events[{p,f,t,r}]`。
`c=0` 表示看不到身份；`r` 是 `move/win/lose/both/flag`。

示例会话：

```
{"id":1,"cmd":"new","map":"four","vis":"dark"}
{"id":2,"cmd":"gen_layout","seat":0}
{"id":3,"cmd":"set_layout","seat":0,"layout":[[0,12],[1,11], ... ]}
{"id":4,"cmd":"genmove","seat":0,"bot":"pimc2"}
```

注意：`new` 之后棋盘是空的，必须先 `set_layout`（自己 `gen_layout` 的结果
或自己的棋谱），否则没有子可走。

## 二、HTTP JSON（服务器）

```bash
./target/release/junqi-server --port 8420 --web web
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/board?map=four\|two` | 棋盘几何：点、公路、铁路、布阵点 |
| GET | `/api/rooms` | 房间列表 |
| POST | `/api/rooms` | 建房：`{map,vis,seats,quick,names}` |
| POST | `/api/observe` | 建议模式：`{map,vis}`，所有座位由一个人输入，`state.report` 为 true |
| POST | `/api/start` | `{room,key}` 开始（电脑自动布阵、人类没布阵则用推荐阵） |
| POST | `/api/layout` | `{room,key,seat,layout}`；`layout:[]` 表示要服务器推荐 |
| POST | `/api/move` | `{room,key,seat,from,to,result}`；`result` 只在建议模式需要 |
| POST | `/api/advice` | `{room,key,seat}` 建议模式下要一步 |
| GET | `/api/state?room=&seat=` | 该座位视角的状态 |

`seats` 是 4 个字符串：`human`、`bot:easy|normal|hard|master`、`open`。

`/api/state` 返回 `{room,map,vis,version,phase,seats[],nodes[],legal[],
events[],turn,winner}`，与 JSON 行协议的字段一致，另外带座位信息。

`result` 取值：`auto`（默认，双方子的信息都知道时由引擎判）、`win`（吃掉对手）、
`lose`（自己被杀）、`both`（兑子）、`flag`（扛旗，对方出局）。

建议模式里 AI 只知道自己的 25 个子和所有子的位置，其余子的身份由
`/api/advice` 现场采样。用 `/api/layout` 把自己的真实布阵提交进去
（`layout` 为 `[{node,code}]`），建议才准。

## 三、外部程序还要什么

- **棋谱**：`events` 已经足够复盘（每手的起点、终点、结果）。
- **完整信息**（例如训练、分析）：把 `vis` 设为 `all`，`nodes` 里就有全部棋子。
- **裁判模式**：一个 key 可以对任意座位发 `move`，只要轮到他走。
  浏览器界面的“代打全桌”就是这个用法。
- **现场建议**：`/api/observe` 建一个房间，按实际对局逐步发 `move` 并带上
  `result`，随时对任何一个座位（包括自己）要 `/api/advice`。

## Python 示例

见 `examples/python_client.py`：建房、布阵、用 AI 走完一局。
