# 四国军棋引擎 · AI · 服务

四国军棋 / 陆战棋的完整实现：规则引擎、AI、浏览器图形界面、联机服务器，
以及给外部程序用的适配器。核心用 Rust，无第三方依赖。

## 现在能做什么

- **两套棋盘**
  - 四国棋盘：129 个点，四家各 6×5 阵地，中间 3×3 九宫，四条弧形铁路。
  - 两国棋盘：经典陆战棋 60 点，两个阵地以三条铁路相连。
  - 一对一四国地图：左右两家空着，棋子可以走进空阵地。
- **规则**：铁路直行、工兵铁路转弯、行营免吃、大本营锁子、地雷不动、
  炸弹同归于尽、工兵挖雷、夺旗出局、无子可动判负、长时间无吃子判和。
- **三种明暗**：暗棋、双明（对家可见）、全明。
- **布阵**：军旗在大本营、地雷在后两排、炸弹不在一线；随机与启发式布阵。
- **AI**：采样确定化搜索（PIMC）、贪心、平铺 UCB 蒙特卡洛、随机基线；
  开局布阵也会从多个候选取优。
- **浏览器界面**：SVG 棋盘、单击走子、自定义棋子名称（司/司令/40 等）、
  AI 建议、代打全桌、房间分享。
- **建议模式**：AI 只看得到你自己的布阵，别人的子由你走、由你告诉它结果
  （吃掉 / 被吃 / 兑子 / 扛旗），每步给出建议；棋局过程从第一手开始输入。
- **服务器**：房间、座位（人/电脑/空位）、HTTP JSON 接口。
- **适配器**：JSON 行协议（stdin/stdout），任意语言都能接入。

## 快速开始

```bash
cargo build --release

# 服务器 + 图形界面（默认 http://127.0.0.1:8420）
./target/release/junqi-server --port 8420 --web web

# 命令行：AI 对战与基准
./target/release/junqi-cli bench --games 4 --map two
./target/release/junqi-cli train --rounds 20 --games 6
./target/release/junqi-cli play --map two --vis all

# 适配器（JSON 行）
./target/release/junqi-cli adapter
```

## 建议模式下怎么下

1. 打开界面 → “对局大厅” → 模式选 **建议模式**。
2. 第一手之前点“输入我方布阵”，点两个自己的子互换，完成后点“完成布阵”。
   不点也可用服务器给的推荐布阵。
3. 按实际对局走：点当前该走那家的子，点目标格。
   - 目标格是空的：直接走过去。
   - 目标格有子：弹窗问结果，选“吃掉对手 / 被吃掉 / 兑子 / 扛旗”。
4. 状态卡里点“让 AI 给建议”，它会从自己的视角算一步（1～100 ms）。

## 目录

```
crates/junqi-core     棋盘、规则、布阵、信息模型、JSON
crates/junqi-ai       评估、搜索、采样、蒙特卡洛、自对弈训练
crates/junqi-server   HTTP 服务与房间
crates/junqi-cli      命令行、基准、训练、适配器
web/                  浏览器界面（index.html / app.js / style.css）
docs/                 规则、架构、适配器、AI 实验记录与建议模式
examples/             外部程序接入示例
```

## 文档

- [docs/RULES.md](docs/RULES.md)：规则细节与实现取舍
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：模块、状态与扩展点
- [docs/ADAPTER.md](docs/ADAPTER.md)：两种适配器接口
- [docs/AI.md](docs/AI.md)：算法、训练与实验结果
