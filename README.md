以下是为您整理的 AIMD（第一性原理分子动力学）后处理分析所涉及的完整计算公式、物理意义及单位换算的 Markdown 文本：

---

# AIMD 动力学与热力学后处理分析核心公式手册

在分子动力学（MD/AIMD）分析中，从底层的原子轨迹数据（直角坐标、晶格矢量）提炼出宏观的输运性质和热力学形貌，依赖于一套严谨的统计力学公式。

---

## 1. 均方位移与晶轴分量（MSD, Mean Squared Displacement）

均方位移是表征移动离子随时间长程长程扩散能力最核心的物理量。

* **总 MSD 计算公式**：

$$\text{MSD}(t) = \langle |\mathbf{r}_i(t) - \mathbf{r}_i(0)|^2 \rangle = \frac{1}{N} \sum_{i=1}^{N} \left[ (x_i(t) - x_i(0))^2 + (y_i(t) - y_i(0))^2 + (z_i(t) - z_i(0))^2 \right]$$


* *物理意义*：体系中所有目标移动原子偏离其初始位置的平方位移的系综平均值。
* *注*：$\mathbf{r}_i(t)$ 必须是经过消除周期性边界跳跃（Unwrap）后的绝对直角坐标。$N$ 为目标移动原子的总数。


* **晶轴方向分量（Anisotropic Components）**：
为了探究晶体结构（如聚阴离子固体电解质、电池电极框架体系）中的各向异性扩散通道，需将位移矢量投影到特定的晶格基矢（$\mathbf{a}, \mathbf{b}, \mathbf{c}$）上：

$$\text{MSD}_a(t) = \frac{1}{N} \sum_{i=1}^{N} \left| (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \cdot \hat{\mathbf{u}}_a \right|^2$$


* 其中，$\hat{\mathbf{u}}_a = \frac{\mathbf{a}}{\|\mathbf{a}\|}$ 是 $\mathbf{a}$ 轴方向的单位矢量。$\text{MSD}_b(t)$ 和 $\text{MSD}_c(t)$ 的计算依此类推。
* **单位**：$\mathring{A}^2$（平方埃）



---

## 2. 扩散系数与爱因斯坦关系式（Diffusion Coefficient, $D$）

* **爱因斯坦关系式（Einstein Relation）**：
在线性扩散三维空间中，当模拟时间足够长、体系进入自扩散区间（Normal Diffusion）时，MSD 与模拟时间 $t$ 满足严格的线性回归关系：

$$\lim_{t \to \infty} \text{MSD}(t) = 6Dt + C$$



因此，自扩散系数 $D$ 的理论计算为：

$$D = \frac{1}{6} \frac{d}{dt} \text{MSD}(t)$$


* **代码中的线性拟合与单位换算**：
程序后台对所选平衡时间窗口（Truncated 截断区间）的曲线进行一元一次方程回归 $y = mt + C$，提取斜率 $m = \frac{d}{dt}\text{MSD}(t)$。
由于数据原生单位为 $\mathring{A}^2/\text{ps}$，而文献常用单位为 $\text{cm}^2/\text{s}$，换算系数为 $10^{-4}$：

$$D \, (\text{cm}^2/\text{s}) = \frac{m \, (\mathring{A}^2/\text{ps})}{6} \times 10^{-4}$$


* **运动指数 / 扩散指数（Motion Index, $\alpha$）**：
用于评估原子实际的运移机制是否符合理想自扩散。公式为：

$$\text{MSD}(t) = B \cdot t^\alpha \implies \ln[\text{MSD}(t)] = \alpha \ln(t) + \ln(B)$$



后台对 $\ln(t) - \ln(\text{MSD})$ 进行线性拟合，其斜率即为 $\alpha$：
* $\alpha = 1$：标准**自扩散**（标准布朗运动）。
* $\alpha < 1$：**亚扩散（Sub-diffusion）**，表明离子受到宿主晶格骨架的强局域束缚（Confined Trapping）。
* $\alpha > 1$：**超扩散（Super-diffusion）**，对应弹道输运或协作协同弹跳机制。



---

## 3. 均方根偏差与回转半径（RMSD & $R_g$）

* **均方根偏差（RMSD, Root Mean Squared Deviation）**：

$$\text{RMSD}(t) = \sqrt{\text{MSD}(t)}$$


* *物理意义*：常用于表征结构偏离动力学初始态的平均距离。因为与时间成非线性关系（$\propto t^{0.5}$），**在严谨的输运性质计算中，必须使用 MSD 代替 RMSD 来做线性扩散拟合**。
* **单位**：$\mathring{A}$


* **回转半径（Radius of Gyration, $R_g$）**：
用于衡量扩散原子簇随时间演化的空间松散度、构象无序度或相变特征。

$$R_g(t) = \sqrt{\frac{1}{N} \sum_{i=1}^{N} |\mathbf{r}_i(t) - \mathbf{r}_{cm}(t)|^2}$$


* 其中，$\mathbf{r}_{cm}(t) = \frac{1}{N}\sum_{i=1}^{N}\mathbf{r}_i(t)$ 是该群原子在 $t$ 时刻的瞬时质心坐标。
* **单位**：$\mathring{A}$



---

## 4. 均方根涨落与温度因子（RMSF & B-factor）

RMSF 表征的是原子在平衡平衡位置附近的**热涨落/局域热振动剧烈程度**，与粒子长程迁移的 MSD 存在本质区别。

* **原子 RMSF 计算公式**：

$$\text{RMSF}_i = \sqrt{\langle |\mathbf{r}_i(t) - \langle \mathbf{r}_i \rangle|^2 \rangle} = \sqrt{\frac{1}{M} \sum_{t=1}^{M} |\mathbf{r}_i(t) - \bar{\mathbf{r}}_i|^2}$$


* 其中 $\bar{\mathbf{r}}_i$ 是第 $i$ 个原子在所选截断区间（共 $M$ 帧）内的**时间平均位置坐标**。
* 其晶轴方向的投影分量（$\text{RMSF}_{i,a}$、$\text{RMSF}_{i,b}$、$\text{RMSF}_{i,c}$）是将波动矢量投影至对应方向单位基矢后求均方根得到。
* **单位**：$\mathring{A}$


* **德拜-瓦勒温度因子（Debye-Waller factor / B-factor）**：
晶体学中用于评估晶格原子局域无序度或各向同性热振动的量，与 RMSF 存在直接映射：

$$B_i = \frac{8\pi^2}{3} \langle \Delta r_i^2 \rangle = \frac{8\pi^2}{3} \text{RMSF}_i^2$$


* **单位**：$\mathring{A}^2$



---

## 5. 自由能景观图（FEL, Free Energy Landscape）

自由能景观图用于定量寻找移动离子运移过程中的局域能量过渡态（Transition States）、最低势阱（Stable Sites）以及亚稳态。

* **玻尔兹曼空间概率重构**：
热力学平衡体系中，某种状态（由选定的宏观序参量 $X, Y$ 描述，如 RMSD 和 $R_g$）出现的空间概率密度 $P(X,Y)$ 满足玻尔兹曼分布：

$$P(X, Y) \propto \exp\left( -\frac{G(X, Y)}{k_B T} \right)$$


* **二维 FEL 计算公式**：
通过对三维轨迹在序参量平面进行二维空间直方图频数统计（`np.histogram2d`），并进行高斯核函数平滑消除统计噪音后，求得相对自由能 $\Delta G$：

$$\Delta G(X, Y) = -k_B T \ln \left[ \frac{P(X, Y)}{P_{\text{max}}} \right]$$


* 其中 $P_{\text{max}}$ 为全空间概率密度的最大值点（将该全局最稳定点定义为自由能零点 $\Delta G = 0$）。
* 在代码常数缩放中，若以电子伏特 $\text{eV}$ 为能级单位，玻尔兹曼常数 $k_B = 8.617333 \times 10^{-5} \text{ eV/K}$：

$$\Delta G(X, Y) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P(X, Y)}{P_{\text{max}}} \right]$$





---

## 6. 一维自由能投影（1D FEL Profile）

当需要沿单一特定反应坐标（如仅观察移动离子的某单一特征变化 $X$）提取离子迁移势垒（Migration Barrier）时，需要用到一维自由能投影。

* **一维 FEL 计算公式**：
一维投影是对多余维度进行配分函数积分（边际概率密度积分）：

$$P(X) = \int P(X, Y) dY$$



在程序中，直接使用一维高斯核密度估计（KDE, Kernel Density Estimation）对 $X$ 序列进行全样本概率扫描得到连续的 $P(X)$，随之带入对数算体：

$$\Delta G(X) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P(X)}{P_{\text{max}}} \right]$$


* *物理应用*：两条自由能局域极小值（势阱）之间的峰值差值，即为该离子在此反应路径上的**长程扩散活化能势垒（$\Delta G_{\text{act}}$）**。



---

## 7. 能量输入与输出单位换算

由于外置清洗能量表 `Energy_Aligned.out` 的单位为 $\text{kcal/mol}$，而第一原理 VASP/CP2K 体系内部 FEL 标度及代码后端的数据内核完全统一基于原子单位制（Atomic Units）。为此，在数据解析载入层（`importer.py`）与计算层执行了如下高精度无缝转换：

* **kcal/mol 转 Hartree（载入层）**：

$$E \, (\text{Hartree}) = \frac{E \, (\text{kcal/mol})}{627.509}$$


* **Hartree 转 eV 相对能级差（计算输出层）**：

$$\Delta E \, (\text{eV}) = (E - E_{\text{min}}) \times 27.211386$$