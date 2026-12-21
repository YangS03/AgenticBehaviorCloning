Write for someone who reads this leaf for the first time and has not seen the video or text it came from.
- Title: a plain phrase saying what to do or what to look at, at most twelve Chinese characters, and a short plain
  English twin. No coined short forms such as “X辨Y” or “锚贴曲面覆层”.
- Statement `{zh, en}`: one Chinese sentence and its English twin, which says the same plainly, no more and no
  less (agents read the English; the Chinese is for review). First the situation in a short clause, then who does what (the hand, the tool,
  the person), then briefly why it works. One rule per leaf. Name only the conditions that decide when the rule
  applies; leave out what every action needs anyway (the part can be reached, held or seen).
- Everyday words: call a thing what people call it (带胶的软材料, 碎屑或火花), not an invented category term
  (柔性黏附层, 去除物料). Use a short clause instead of a stack of nouns (接东西的一边也跟着动, not 承接处响应).
- The statement speaks of kinds of things; the concrete case goes in a separate `example` `{zh, en}`: one short
  everyday task a reader knows, in which it is plain why the rule is needed (给离心管贴标签). Say what is done to
  what; do not narrate a clip (no colours, no left or right hand). Use the source's task when it has one. No “例：”.
- A note, when a leaf needs one, is `{zh, en}` as well.
- Neither field has numbers or brand names. When rewriting, keep the steps, the deciding conditions and any hedge.

Bad → good (the good wording is the target):
- 喷出物辨接合 — 工作接触被遮挡且去除物料可见其来源时，依据喷出物判断工具已接合及其大致位置，因为物料从工作界面附近产生。
  → **看飞出的碎屑判断已经切上 / Tell the tool is cutting from flying debris** — 看不到工具和工件的接触点时，看碎屑或火花从哪飞出来：一出现就说明已经接触上了，飞出的地方就在接触点附近。 例：用角磨机切钢管，手挡住了切口，就看火花。
- 锚贴曲面覆层 — 柔性黏附层与曲面可及时，先将局部贴牢保持对位，再逐处压贴余料使其沿曲面服帖。
  → **先粘牢一端，再顺着曲面压平 / Fix one end, then smooth along the curve** — 往弯曲表面上贴软的带胶材料时，先压牢一小段定住位置，再顺着曲面一点点往前压，这样不歪也不起皱。 例：给离心管贴标签。
- 载荷与承接辨转移 — 释放过程被遮挡而载荷前后变化与承接处响应可见时，载荷减少且承接处出现相应变化可提示物料已转移，但仍需考虑其他可能原因。
  → **看两边的变化判断是否倒进去 / Watch both sides to tell if material transferred** — 看不到东西落下时，手里的容器变轻、接东西的一边也跟着动，说明东西可能倒进去了，还要看看有没有别的原因。 例：往纸袋里倒豆子，袋口挡住了视线。
- **按住软面的边防止它跑 / Pin a soft sheet by its edge** — 在铺开的布或纸上做局部操作时，按住操作区以外的边缘，材料就不会跟着手滑走。 例：擦桌布上的一块污渍时，另一只手按住桌布一角。

Branch 1 (world description) and 4.1.4 (contact through a tool) add these rules; in branch 1 they replace the
action wording above.
- First ask whether the node is one thing you can point to or a concept: a class with several common kinds, so a
  reader would ask “哪一种？” (金属、滤网与漏勺、串联开链). A concept is a category: a category summary of what the
  class covers and a split by a difference in the world; growth adds its kinds as children later, and a category
  with no children yet is fine. Never turn a concept into a leaf by picking one kind or inventing an example. A
  concept needs a good name too: an everyday or encyclopedia class name, never a coined or method-shaped one.
- A leaf names one thing a reader can point to in a video or scene. Branch 1: a kind of object or part, a property
  value, a relation, a mechanism type or a state. 4.1.4: one visible tool action (pick, hold, align, push, withdraw,
  put down, hand over).
- Title: the everyday name, or a standard term that has its own encyclopedia entry; at most one modifier before the
  head word. No stacked modifiers, no coined “X部/X段/X端/X面” class names, no method names.
- Branch-1 statement: what it is (what it looks like or is made of), then one cue you can see, hear or feel when you
  meet it. Never how a simulator checks, models or computes it (“仿真可检查……”“模型里用……”“射线……”).
- Not a branch-1 leaf: a modelling recipe, a measuring or judging method, a solver parameter, planning advice, or
  estimating a value from video. Report estimation `elsewhere` (6.4) and how to push, grasp or place `elsewhere`
  (branch 2 or 4.2); report a simulation method (how to model, measure, judge or read it in a simulator)
  `elsewhere` with target 1.5.1 object modelling, 1.5.2 property measurement, 1.5.3 relation judging or 1.5.4
  state reading (branch 1.5, Simulation representation and judging, where such methods are leaves).
- A branch-1 category is complete when the three commonest home, kitchen or workbench cases each have a child: at
  least three concrete leaves, two only for a truly two-valued split. Its split is a difference in the world (kind,
  form, material, relation, state value), never a modelling or measuring aspect. No catch-all leaf (“其他……”).

Branch-1 bad → good:
- 内角板边承托夹 — 边缘承托夹从工件边缘背侧限制退移，仿真可检查夹面是否覆盖承托区域……
  → **搁板托 / Shelf support pin** — 插在柜子侧板孔里的小托，搁板的角搭在上面；拔掉一个，那一角的搁板就往下塌。
  例：调书柜搁板高度时，把搁板托挪到上一排孔里。
- 视线被挡 — 仿真从观察点朝目标点发出射线…… → **被挡住看不见 / Hidden behind something** — 目标和相机之间隔着不透明的东西，只看到挡在前面的那个。 例：从桌边看杯子，杯身挡住了杯柄。
- 轴对齐与有向包围盒、可见比例不足 → measuring methods, not things: `elsewhere` 1.5.2 / 1.5.3.
- 闭合包围型面 (a concept with a coined name) → the category **闭口扳手头 / Closed wrench heads**, kinds grown later;
  not a leaf about one of them.
- Good as they are: 斜靠 (a relation), 弹簧止动卡点 (a mechanism), 扳手套到底再用力 (4.1.4); 泡沫与软木 is a good
  concept (a material class) to grow, not a leaf to give an example.
