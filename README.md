# CompPost Suite Pro (Micro-Toolchain)

专为计算材料学、凝聚态物理、固态电池电化学储能体系与固体电解质研发打造的高性能、解耦微工具链后处理分析平台[cite: 22]。

---

## 架构演进与设计哲学：微工具链架构 (Micro-Toolchain Design)

平台全面摒弃了传统科研软件庞大臃肿、单点依赖严重、难以二次开发的巨石型（Monolith）架构，重构为“微工具链架构”（Micro-Toolchain Architecture）：

1. **绝对独立运行（Zero-Coupling Standalone）**：
每个子模块（如 `AIMDtools`, `Trajtools`, `Chgcartools`, `PDOStools` 等）均为完备且自洽的独立工程，内部自带输入输出解析引擎、后台计算线程、绘图类与独立的桌面入口（`main.py`）。不依赖外部公共核心库即可双击或命令启动。


2. **PYW 双击启动与统一工作区（无 .cmd、无控制台）**：
双击 `Start-CompPost.pyw` 会直接打开包含全部 7 个模块的统一主窗口
（`comppost_workspace.py`）；也可以双击 `Start-Modules` 文件夹中的
`Start-AIMDtools.pyw` 等启动单个模块，
或使用 `python -m <Tool>.main` / 安装后的 `comppost-*` 命令。
`.pyw` 由系统签名的 `pyw.exe` 打开，`comppost_boot.py`（纯标准库）自动寻找
依赖环境后通过 `pythonw.exe` 启动 GUI，不经过 `.cmd`，无控制台窗口。


3. **消除路径陷阱（Dual-Context Path Safety）**：
所有子模块在 `main.py` 中保留最小化的根路径寻址，使源码目录直接启动与安装后模块启动都可用，彻底杜绝 `ModuleNotFoundError`。



```text
CompPost/
├── comppost_launch.py        # 独立工具共享启动层：QApplication、主题、PDF 报告、窗口级线程清理
├── comppost_boot.py          # .pyw 启动器的纯标准库 Python 环境探测与 pythonw 启动逻辑
├── comppost_workspace.py     # 统一主窗口：7 个模块 Tabs 与汇总 PDF 报告
├── Start-CompPost.pyw        # 双击启动器：默认直接打开统一主窗口，可带工具名参数
├── Start-Modules/            # 各工具独立双击启动器（共 7 个）
│   ├── Start-AIMDtools.pyw
│   ├── Start-Trajtools.pyw
│   └── ...                   # CHGCAR / PDOS / HopTrack / PolyStrain / Settings
│
├── AIMDtools/                # 【独立工具 1】AIMD 输运扩散、热力学与声子谱分析套件
│   ├── main.py               # 独立启动桌面应用
│   ├── view.py               # 统一交互工作区
│   ├── exports.py            # 批量导出动作 mixin（MSD/RMSD/FEL/CHGCAR 等）
│   ├── plot_dispatch.py      # 绘图模式切换 mixin
│   ├── plots.py              # 高斯密度映射、2D/3D FEL、VACF 与声子 VDOS 绘图类
│   ├── worker.py             # 周期性边界展开、质心校正与各向异性扩散求解核心
│   ├── dialogs.py            # 报表导出、数据拼接与超胞 CHGCAR 导出窗口
│   └── utils.py              # 内置轨迹与晶格数据解析引擎
│
├── Trajtools/                # 【独立工具 2】轨迹时序切割、配位与静态多面体拓扑套件
│   ├── main.py               # 独立启动桌面应用
│   ├── view.py               # 结构预览与子标签协调器
│   ├── tab_rdf.py            # 单原子/元素对高分辨 RDF 与积分配位数 N(r)
│   ├── tab_coord.py          # 键长/键角畸变矩阵、Robinson 方差与 ECoN 有效配位数
│   ├── tab_strain.py         # 静态多面体凸包体积、表面积与球形度 (Sphericity)
│   ├── tab_voronoi.py        # 静态 Voronoi 拓扑指数  与共面/共边连通网络
│   ├── tab_extract.py        # 多面体物理切片、真空盒填充与坐标对齐导出
│   ├── tab_steinhardt.py     # Steinhardt 取向序参量 q4/q6 与相分类
│   ├── tab_connectivity.py   # 多面体顶点/棱/面共享连通网络 (CS/ES/FS)
│   ├── tab_order_evolution.py# 逐帧 q4/q6 演化时序（依赖 trajectory 通道）
│   ├── tab_frame_evolution.py# 逐帧 RDF 配位数 / Voronoi / 平均键长 / 配体交换率
│   ├── trajectory.py         # 轨迹数据通道：XYZ 帧 + 晶格的逐帧惰性访问
│   ├── compute_worker.py     # 通用后台计算 worker（纯函数 + result/error 信号）
│   └── utils.py              # 内置 POSCAR/CIF/XYZ 结构读写引擎
│
├── Chgcartools/              # 【独立工具 3】电荷/静电势平面平均、功函数、差分电荷与多边形切面分析
│   ├── main.py               # 独立启动桌面应用
│   ├── view.py               # 1D 剖面与 2D 晶胞切片交互工作区
│   ├── plots.py              # 一维剖面/二维切片渲染 mixin
│   ├── worker.py             # 异步大文件读取与三端差分计算后台线程
│   ├── core.py               # 非正交投影几何积分、宏观滑动平均滤波与任意米勒晶面插值引擎
│   └── requirements.md       # 依赖说明（统一指向根目录 pyproject.toml）
│
├── PDOStools/                # 【独立工具 4】自旋极化量子态密度与催化能带中心分析套件
│   ├── main.py               # 独立启动桌面应用
│   ├── view.py               # 学术级投影态密度画板与交互式能带中心分析器
│   ├── plots.py              # PDOS/COHP 绘图与前沿轨道描述符 mixin
│   ├── exports.py            # Origin 数据导出 mixin
│   ├── worker.py             # PDOS/COHP 异步解析 worker
│   └── core.py               # 多列数据对齐、高阶能带矩（中心与带宽）积分引擎
│
├── HopTracktools/            # 【独立工具 5】离子跃迁追踪、驻留动力学与动态 Voronoi 喉道呼吸分析套件
│   ├── main.py               # 独立启动桌面应用
│   ├── view.py               # 跳跃时间线、Weibull 等待时间、位点动力学、Voronoi 喉道分析界面
│   ├── worker.py             # 参考格点匹配、跳跃矢量、位点转移统计、动态 Voronoi 与喉道求解核心
│   └── utils.py              # 内置轨迹时序解析器
│
├── PolyStraintools/          # 【独立工具 6】动态多面体体积追踪与晶格呼吸应变分析套件
│   ├── main.py               # 独立启动桌面应用
│   ├── view.py               # 散点云映射、时间演化、真实应变张量与晶格呼吸主工作区
│   ├── plots.py              # d ~ V 映射图、系综均值 Profile、呼吸 FFT 与应变张量/旋转绘图类
│   ├── worker.py             # 逐帧凸包体积、形变梯度真实应变张量、主应变与旋转角求解核心
│   └── utils.py              # 内置时序数据流解析器
│
└── Settingstools/            # 【独立工具 7】视觉风格管理与 Matplotlib 配色联动中心
    ├── main.py               # 独立启动桌面应用
    ├── view.py               # 风格切换与即时渲染沙盒
    └── manager.py            # 全局 QSS 调色板引擎、Matplotlib 参数联动与持久化存储

```

---

## 核心物理量、计算公式与谱线物理意义

### 1. 宏观输运动力学与微观协同机制 (AIMD Transport Dynamics)

#### 均方位移 (MSD, Mean Squared Displacement)

表征移动载流子（$\text{Li}^+, \text{Na}^+, \text{Mg}^{2+}, \text{F}^-$ 等）随时间在三维实空间偏离初始格位的统计扩散范围。

* **总 MSD 算式**：



$$\text{MSD}(t) = \langle \Vert{}\mathbf{r}_i(t) - \mathbf{r}_i(0)\Vert{}^2 \rangle = \frac{1}{N} \sum_{i=1}^{N} \left[ (x_i(t) - x_i(0))^2 + (y_i(t) - y_i(0))^2 + (z_i(t) - z_i(0))^2 \right]$$

其中 $\mathbf{r}_i(t)$ 为消除跨周期边界跳跃（Unwrap）并扣除宿主框架质心漂移（COM Drift Fix）后的绝对直角坐标。MSD 随时间增长的斜率正比于宏观离子电导率。单位：$\text{Å}^2$。

* **各向异性晶轴投影分量 ($\text{MSD}_a, \text{MSD}_b, \text{MSD}_c$)**：



$$\text{MSD}_a(t) = \frac{1}{N} \sum_{i=1}^{N} \left\vert{} (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \cdot \hat{\mathbf{u}}_a \right\vert{}^2, \quad \hat{\mathbf{u}}_a = \frac{\mathbf{a}}{\Vert{}\mathbf{a}\Vert{}}$$

用于判定一维链状、二维层状或三维各向同性输运通道。

#### 自扩散系数 ($D_{\text{tracer}}$) 与运动机制指数 ($\alpha$)

* **爱因斯坦关系式 (Einstein Relation)**：



$$D = \frac{1}{6} \lim_{t \to \infty} \frac{\mathrm{d}}{\mathrm{d}t} \text{MSD}(t) \implies D \, (\text{cm}^2/\text{s}) = \frac{\text{Slope} \, (\text{Å}^2/\text{ps})}{6} \times 10^{-4}$$

（单晶轴投影计算时分母为 2：$D_a = \frac{\text{Slope}_a}{2} \times 10^{-4}$）。

* **运动机制指数 (Motion Index, $\alpha$)**：



$$\text{MSD}(t) = B \cdot t^\alpha \implies \ln[\text{MSD}(t)] = \alpha \ln(t) + \ln(B)$$

* $\alpha = 1.0$（标准自扩散 / 布朗运动）：表明载流子已跨出局域势阱，进入长程连续随机行走区。


* $\alpha < 1.0$（亚扩散 / Sub-diffusion）：表明载流子被晶格骨架笼蔽束缚（Cage Trapping），主要为势阱内的热振动。


* $\alpha > 1.0$（超扩散 / Super-diffusion）：表明存在弹道输运、协同推挤跃迁或相变诱导的定向集体流动。



#### 集体位移、集体扩散系数 ($D_\sigma$) 与哈文比率 (Haven Ratio, $H_R$)

* **集体电荷质心位移与 $D_\sigma$**：



$$\text{MSD}_{\text{col}}(t) = \frac{1}{N} \left\Vert{} \sum_{i=1}^{N} (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \right\Vert{}^2, \quad D_\sigma = \frac{1}{6} \lim_{t \to \infty} \frac{\mathrm{d}}{\mathrm{d}t} \text{MSD}_{\text{col}}(t)$$

* **哈文比率 ($H_R$)**：



$$H_R = \frac{D_{\text{tracer}}}{D_\sigma}$$

* $H_R \approx 1.0$（独立跃迁）：离子在空位间独立跳跃，无电荷运动耦合。


* $H_R < 0.85$（协同推挤 / Knock-on 机制）：离子跳跃诱发相邻离子协同向前推挤，集体电荷位移大于示踪位移，是超离子导体的典型特征。


* $H_R > 1.15$（反协同 / 关联碰撞）：离子跳跃后极易因局域排斥反弹回原格位，抑制宏观净电荷输运。



---

### 2. 振动光谱学与晶格声子动力学 (Vibrational Dynamics & VDOS)

#### 速度自相关函数 (VACF, Velocity Autocorrelation Function)

$$C_v(t) = \frac{\sum_{i=1}^N \langle \mathbf{v}_i(0) \cdot \mathbf{v}_i(t) \rangle}{\sum_{i=1}^N \langle \mathbf{v}_i(0) \cdot \mathbf{v}_i(0) \rangle}$$

* $t=0$ 处 $C_v(0) = 1.0$：初始速度记忆完全保留。


* 首次穿过零点并出现负极小值（Cage Effect 笼效应）：表明移动离子撞击到周围阴离子骨架并发生速度反弹。


* 长时阻尼衰减至 0：系统失去初始微观动力学记忆，进入统计平衡态。



#### 声子振动态密度谱 (VDOS / Phonon Spectrum)

$$\text{VDOS}(\nu) = \int_0^\infty C_v(t) \cdot w(t) \cos(2\pi \nu t) \, \mathrm{d}t, \quad \nu \, (\text{cm}^{-1}) = \nu \, (\text{THz}) \times 33.3564$$

* $\nu \to 0$ 处强度 $\text{VDOS}(0) > 0$：表明体系存在宏观平移扩散（$D \propto \text{VDOS}(0)$）。


* 中低频峰（$100 \sim 300\text{ cm}^{-1}$）：对应移动阳离子的晶格呼吸骨架摇摆声子模（Attempt Frequency / 尝试跳跃频率）。


* 高频峰（$> 500\text{ cm}^{-1}$）：对应过渡金属-氧/多阴离子团簇（如 $\text{P-O, S-O}$）的局域高频键伸缩振动。



---

### 3. 热力学自由能形貌与反应路径 (Free Energy Landscape)

#### 玻尔兹曼自由能分布 ($\Delta G$) 与一维势垒 (1D Profile)

* **二维自由能形貌 (2D FEL)**：



$$\Delta G(X, Y) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P(X, Y)}{P_{\text{max}}} \right]$$

$X, Y$ 为构型序参量（如 RMSD, 回转半径 $R_g$ 或主成分分量 PC1, PC2）。全局概率最大点定义为基态能级零点（$\Delta G = 0\text{ eV}$）。能量漏斗与势阱代表亚稳态构型，鞍点代表离子迁移过渡态。

* **一维迁移自由能势垒 (1D Migration Barrier)**：



$$\Delta G(X) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P_{\text{KDE}}(X)}{P_{\text{max}}} \right]$$

沿单反应坐标提取的相对能量起伏，波谷与波峰之差即为自由能活化能垒（$\Delta G_{\text{act}}$）。

---

### 4. 晶体微观配位、键合与几何畸变 (Coordination & Structural Distortion)

#### 径向分布函数 ($g(r)$) 与积分配位数 ($N(r)$)

$$g(r) = \frac{1}{4\pi r^2 \rho_0 \Delta r} \frac{\langle N(r, r+\Delta r) \rangle}{N_{\text{center}}}, \quad N(r) = 4\pi \rho_0 \int_0^r {r'}^2 g(r') \, \mathrm{d}r'$$

第一尖锐峰位置 $r_{\text{peak}}$ 对应平均平衡化学键长；峰谷截断点对应第一配位壳层半径；$N(r)$ 在第一峰谷处的平台高度直接给出几何配位数。

#### 晶体学畸变指数 (Baur Distortion $D$, Robinson $\sigma^2$, Quadratic Elongation $\lambda$)

* **Baur 键长畸变指数 ($D$)**：



$$D = \frac{1}{N_{\text{bond}}} \sum_{i=1}^{N_{\text{bond}}} \frac{\vert{}d_i - \bar{d}\vert{}}{\bar{d}}$$

* **Robinson 键角方差 ($\sigma^2$)**：



$$\sigma^2 = \frac{1}{N_{\text{angle}} - 1} \sum_{j=1}^{N_{\text{angle}}} (\theta_j - \theta_{\text{ideal}})^2$$

* **二次伸长率 (Quadratic Elongation, $\lambda$)**：



$$\lambda = \frac{1}{N_{\text{bond}}} \sum_{i=1}^{N_{\text{bond}}} \left( \frac{d_i}{d_0} \right)^2$$

#### Hoppe 有效配位数 (ECoN, Effective Coordination Number)

$$\text{ECoN} = \sum_{i=1}^{N} w_i, \quad w_i = \exp\left[ 1.0 - \left( \frac{d_i}{d_{\text{av}}} \right)^6 \right], \quad d_{\text{av}} = \frac{\sum d_i \cdot \exp[1.0 - (d_i/d_{\text{min}})^6]}{\sum \exp[1.0 - (d_i/d_{\text{min}})^6]}$$

为远距离弱键合配体赋予基于距离衰减的连续平滑权重 $w_i$，精确给出非标准多面体的连续有效配位数值。

---

### 5. Voronoi 空间剖分与动态扩散喉道 (Voronoi Topology & Networks)

#### Voronoi 拓扑指数 ($\langle n_3, n_4, n_5, n_6 \rangle$)

构建实空间配位胞。$n_i$ 代表该 Voronoi 多面体中由 $i$ 条边构成的多边形面的数量。$\langle 0, 0, 12, 0 \rangle$ 对应理想二十面体；$\langle 0, 6, 0, 8 \rangle$ 对应截角八面体（BCC 特征）；$\langle 0, 6, 0, 0 \rangle$ 对应标准八面体。

#### 动态骨架喉道瓶颈半径 ($R_{\text{bottle}}(t)$)

$$R_{\text{bottle}}(t) = \sqrt{\frac{A_{\text{facet}}(t)}{\pi}}$$

移动离子在相邻配位笼之间迁移时穿过的共享 Voronoi 多边形截面面积。其时序演化曲线直接反映晶格热振动呼吸作用对离子扩散瓶颈通道的瞬时开闭效应。

---

### 6. 动态多面体微区应变与呼吸模式 (Dynamic Polyhedral Strain)

#### 局域体积应变 ($\varepsilon_{\text{vol}}$) 与剪切应变 ($\eta_{\text{shear}}$)

$$\varepsilon_{\text{vol}}(t) = \frac{\bar{V}(t) - V_0}{V_0} \times 100\%, \quad \eta_{\text{shear}}(t) = \frac{\vert{}\bar{V}(t) - V_0\vert{}}{2 V_0} \times 100\%$$

表征由离子价态波动、极化子跳跃或机械应力诱发的晶格微区膨胀/收缩应变。

#### 晶格呼吸振动谱 (Breathing Mode Phonon FFT)

$$I(\nu) = \left\vert{} \mathcal{F} \left\{ (\bar{V}(t) - \langle V \rangle) \cdot w(t) \right\} \right\vert{}$$

将多面体平均体积的时域波动进行傅里叶变换，识别多阴离子骨架（如 $\text{PO}_4^{3-}, \text{SiO}_4^{4-}$）的主导呼吸振动频率峰。

---

### 7. 离子跳跃动力学与格位网络统计 (Ion Hopping Kinetics)

#### 驻留时间概率分布 ($P(\tau)$) 与尝试频率 ($\Gamma$)

$$P(\tau) = \Gamma \cdot \exp(-\Gamma \tau), \quad \Gamma = \frac{1}{\langle \tau \rangle} \, (\text{ps}^{-1} \text{ 或 } \text{THz})$$

反映微观马尔可夫泊松跳跃过程与宏观迁移速率常数。

---

### 8. 自旋量子电子结构分析 (Quantum SpinLab & PDOS)

#### 费米能级对齐与自旋密度算式

* 自旋密度差分谱：$\Delta D(E) = D_\uparrow(E) - D_\downarrow(E)$

* 自旋极化率：$P(E) = \frac{D_\uparrow(E) - D_\downarrow(E)}{D_\uparrow(E) + D_\downarrow(E)}$

* 累积净自旋电子数：$\Delta N(E) = \int_{-\infty}^{E} (D_\uparrow(E') - D_\downarrow(E')) \, \mathrm{d}E'$


#### 能带中心 ($\varepsilon$) 与带宽宽度 ($W$)

$$\varepsilon = \frac{\int_{E_{\min}}^{E_{\max}} E \cdot \rho(E) \, \mathrm{d}E}{\int_{E_{\min}}^{E_{\max}} \rho(E) \, \mathrm{d}E}, \quad W = \sqrt{\frac{\int_{E_{\min}}^{E_{\max}} (E - \varepsilon)^2 \cdot \rho(E) \, \mathrm{d}E}{\int_{E_{\min}}^{E_{\max}} \rho(E) \, \mathrm{d}E}}$$

用于评估 Hammer-Nørskov $d$-带中心以及过渡金属-配体轨道耦合能隙。

---

### 9. 三维电荷密度剖面、功函数与任意晶面切片分析 (CHGCAR / LOCPOT Analysis)

#### 非正交晶系几何严密投影与线电荷密度 ($\bar{\rho}$)

对于任意晶胞（含斜晶系、六方晶系等），沿晶轴投影分层时，截面由基矢 $\mathbf{a}_1, \mathbf{a}_2$ 构成，截面物理面积为 $A_c = \Vert{}\mathbf{a}_1 \times \mathbf{a}_2\Vert{}$，垂直法向投影高度为：

$$h_{\text{proj}} = \frac{V}{\Vert{}\mathbf{a}_1 \times \mathbf{a}_2\Vert{}}$$

* **一维线电荷密度**：$\bar{\rho}(z) = \frac{\text{raw\_avg}(z)}{h_{\text{proj}}}$（单位：$\text{e/\AA}$）。
* **累积电荷积分**：$N(z) = \int_0^z \bar{\rho}(z') \, \mathrm{d}z'$，全晶胞积分精确守恒等于价电子总数。

#### 静电势平台、真空能级与功函数 ($\Phi$)

在解析表面 Slab 模型的 `LOCPOT` 时，提取晶胞真空层平坦区域的静电势极大值作为真空能级 $E_{\text{vac}}$，结合费米能级 $E_F$ 计算功函数：

$$\Phi = E_{\text{vac}} - E_F$$

#### 三端差分电荷转移量 ($\Delta\rho$ & $\Delta q$)

$$\Delta\rho(\mathbf{r}) = \rho_{\text{AB}}(\mathbf{r}) - \rho_{\text{A}}(\mathbf{r}) - \rho_{\text{B}}(\mathbf{r})$$

$$\Delta q(z) = \int_0^z \Delta\bar{\rho}(z') \, \mathrm{d}z'$$

量化吸附质与基底之间的电子得失与界面偶极极化。

#### 双重滑动宏观平均滤波 (Macroscopic Average)

消除原子核附近剧烈的高频势能振荡，提取界面阶梯台阶势垒：

$$\bar{\bar{V}}(z) = \frac{1}{L} \int_{z - L/2}^{z + L/2} \bar{V}(z') \, \mathrm{d}z'$$

#### 任意米勒晶面 $(hkl)$ 截交多边形切片 (2D Polygon Slicing)

计算切平面 $\mathbf{r} \cdot \mathbf{n} = d$ 与单胞 12 条棱的空间几何交点，构建真实物理边界多边形，利用三线性插值仅在单胞多边形内部进行等高线与热图着色（保持 $\text{aspect} = \text{'equal'}$），单胞外区域自动遮罩透明。

---

## 快速上手与运行方式

### 1. Windows 双击启动 (PYW)

直接双击项目根目录下的 `.pyw` 文件：

```text
Start-CompPost.pyw                     # 统一主窗口
Start-Modules\Start-AIMDtools.pyw      # 单独打开 AIMDtools
Start-Modules\Start-Trajtools.pyw
Start-Modules\Start-Chgcartools.pyw
Start-Modules\Start-PDOStools.pyw
Start-Modules\Start-HopTracktools.pyw
Start-Modules\Start-PolyStraintools.pyw
Start-Modules\Start-Settingstools.pyw
```

`Start-CompPost.pyw` 不带参数时直接打开统一主窗口；也可以通过参数指定模块，
例如在 cmd 中运行 `pythonw.exe Start-CompPost.pyw aimd`。

`.pyw` 启动器由系统签名的 `pyw.exe` 执行，不经过 `.cmd` 的未知发布者检查，
也不会保留控制台窗口。`comppost_boot.py` 会自动寻找可导入 GUI 依赖的 Python：
优先使用环境变量 `COMPPOST_PYTHON`，其次使用项目内虚拟环境、名为 `ml` 的
conda 环境（`D:\anaconda` 等常见路径，可用 `COMPPOST_CONDA_ENV` 修改），最后
尝试 `py -3` 与 PATH 中的 Python。使用 `COMPPOST_DRY_RUN=1` 只打印解析结果。

### 2. 各子模块独立启动 (Standalone CLI)

每个子工具均可单独启动，互不干扰。在仓库根目录下可以直接运行：

```bash
# 启动动力学分析套件
python AIMDtools/main.py
# 也可以使用模块方式
python -m AIMDtools.main

# 启动轨迹与多面体拓扑套件
python Trajtools/main.py

# 启动电荷密度与静电势分析套件
python Chgcartools/main.py

# 启动量子态密度分析套件
python PDOStools/main.py

# 启动离子跳跃追踪套件
python HopTracktools/main.py

# 启动动态多面体应变分析套件
python PolyStraintools/main.py

# 启动视窗风格管理套件
python Settingstools/main.py
```

安装为可编辑包后，还可以使用控制台命令：

```bash
pip install -e .
comppost-aimd
comppost-traj
comppost-chgcar
comppost-pdos
comppost-hoptrack
comppost-polystrain
comppost-settings
```

每个独立窗口顶部都带有当前模块的 PDF Report 按钮；启动时会自动应用 Settings 中保存的主题。

### 3. 运行回归测试 (Regression Tests)

依赖与测试配置统一在根目录 `pyproject.toml`。首次运行前安装测试依赖：

```bash
pip install -e ".[test]"
```

在项目根目录执行：

```bash
python -m pytest
```

测试为无头运行（Qt 使用 `offscreen` 平台、matplotlib 使用 `Agg`），无需图形界面。
覆盖范围包括 PBC 轨迹展开、Steinhardt 序参量（含旋转不变性）、平面平均总电子数守恒、
能带矩/带隙、以及 GUI 渲染路径的崩溃与警告类回归。
