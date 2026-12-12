# 架构

## 分层

```
浏览器界面 (web/)  ──HTTP JSON──►  junqi-server（房间、座位、机器人）
                                        │
命令行 / 脚本  ──JSON 行──►  junqi-cli adapter
                                        │
                                   junqi-ai（各种 Bot）
                                        │
                                   junqi-core（规则与状态）
```

- `junqi-core` 不含随机策略，也不做 I/O。除 `std::sync::Arc<Board>` 外没有共享状态。
- `junqi-ai` 只依赖 core。`Bot` trait 是唯一对外的 AI 接口。
- `junqi-server` 只依赖 core 和 ai，不修改规则。
- 外部程序通过两种适配器接入：HTTP JSON（服务器）或 JSON 行（CLI）。

## core 的数据模型

`Board`（每个地图一份，按需构造，可 `Arc` 共享）：

- `x, y, nk, home`：每个点的坐标、类型（兵站/行营/大本营）、所属阵地。
- `road`：公路一步可达的点（含行营的斜线）。
- `rail`：铁路一步可达的点（工兵转弯用）。
- `lines`：最大的铁路“直线”，包含四条墙角弧线。非工兵只能沿某一条
  `lines` 前后走，因此“不能拐直角弯”是天然的。
- `lines_of[node]`：该点所在的所有直线与位置，走法生成只查这里。
- `setup / hq / front`：布阵点、大本营、锋线。

`Game`（可 `Clone`，克隆只拷数组，棋盘是 `Arc`）：

- `code[node]`、`owner[node]`：真实棋局。
- `known[node]`：公开信息（例如撞雷后雷被公开、司令阵亡后军旗公开）。
- `vis`：暗棋 / 双明 / 全明，`visible(viewer, node)` 统一给出“某座位能看到什么”。
- `teams[4]`、`seats[4]`、`alive[4]`：阵营与淘汰。
- `legal_moves()` / `apply()`：走法与判定，包含无子可动淘汰与和棋计数。
- `determinize(viewer, rng)`：按“该座位已知的信息 + 各种子的数量 + 军旗/地雷
  的位置约束”随机补全一个完整局面。AI 用它处理暗棋。

## AI 接口

```rust
pub trait Bot: Send {
    fn name(&self) -> String;
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv>;
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)>;
}
```

`choose` 只应使用 `g.visible(seat, ..)` 能看到的（`determinize` 已保证）。
`layout` 决定开局布阵，所以“摆阵”也是 AI 的一部分。

现有实现：`RandomBot`、`GreedyBot`、`PimcBot`（采样 + alpha-beta）、
`MctsBot`（平铺 UCB + 随机走子）。

## 服务器

- 单进程、每个连接一个线程，`Arc<Mutex<HashMap<Room>>>` 保存房间。
- 房间有 4 个座位：人类 / 电脑（easy、normal、hard、master）/ 空位。
- 电脑轮到就走，触发点是“有人请求状态”；每次最多走 4 步，避免一次请求卡太久。
- 所有接口都是 JSON，浏览器界面只是其中一个客户端。

## 扩展点

| 想做的事 | 改哪里 |
| --- | --- |
| 新棋盘 | `board.rs` 加一个 `build_*`，填点、公路、铁路直线 |
| 新规则变体（炸弹满天飞等） | `game.rs` 的 `can_land` / 走法生成 / `fight` 加开关 |
| 新 AI | 实现 `Bot`，在 `arena.rs` 里对比 |
| 新界面 | 任意语言，用 HTTP 或 JSON 行协议 |
| 训练 | `train.rs` 换目标函数或算法（交叉熵、策略梯度等） |
| 棋谱 | `Game::history` 已记录每一手的 `Hist`，可直接序列化 |

## 性能

- 走法生成只遍历点位表与预先算好的铁路直线，四国棋盘 129 点时单次约 10-30 µs。
- `Game::clone_light()` 只拷 4 个 129 字节数组和几个标量，约 1 µs。
- 采样搜索（depth 2，4 样本）在两国地图约 1-2 ms/步，四国约 10-25 ms/步。
- 全明模式不需要采样，可以直接深度搜索。
