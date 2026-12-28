import numpy as np
import matplotlib.pyplot as plt

class PolyStrainPlotter:
    @staticmethod
    def plot_dist_vs_vol_scatter(fig, ax, res, sel_site_idx):
        """1. 绘制位移距离-瞬时多面体体积散点图（支持全系综散点与单原子时间着色）"""
        elem = res['targetElem']
        t = res['time_ps']
        N_sites = res['vol_time_all'].shape[1]
        colors = [plt.cm.turbo(i) for i in np.linspace(0.05, 0.95, max(1, N_sites))]

        if sel_site_idx == 0:
            for s in range(N_sites):
                d_s = res['dist_time_all'][:, s]
                v_s = res['vol_time_all'][:, s]
                valid = v_s > 0
                if np.any(valid):
                    ax.scatter(d_s[valid], v_s[valid], color=colors[s], label=f'{elem}#{s+1}', alpha=0.6, s=15, edgecolor='none')

            d_all = res['all_dist_flat']
            v_all = res['all_vol_flat']
            if len(d_all) > 2:
                p = np.polyfit(d_all, v_all, 1)
                x_line = np.linspace(np.min(d_all), np.max(d_all), 100)
                ax.plot(x_line, np.polyval(p, x_line), color='#e11d48', lw=2.2, ls='--', 
                        label=f'Global Trend (Slope: {res["slope_dv_dd"]:.3f} Å²)')

            ax.set_title(rf"All {elem} Sites: Distance vs Polyhedral Volume (d ~ V) [Site-Colored]")
            ncol = min(4, max(1, (N_sites + 1) // 10 + 1))
            ax.legend(loc='upper right', fontsize=7.5, ncol=ncol, framealpha=0.9)
        else:
            s = sel_site_idx - 1
            d_s = res['dist_time_all'][:, s]
            v_s = res['vol_time_all'][:, s]
            valid = v_s > 0
            d_valid = d_s[valid]
            v_valid = v_s[valid]

            sc = ax.scatter(d_valid, v_valid, c=t[valid], cmap='viridis', alpha=0.75, s=25, edgecolor='none')
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("Simulation Time (ps)", fontsize=8)

            if len(d_valid) > 2:
                p_s = np.polyfit(d_valid, v_valid, 1)
                x_line = np.linspace(np.min(d_valid), np.max(d_valid), 100)
                ax.plot(x_line, np.polyval(p_s, x_line), color='#e11d48', lw=2.2, ls='--', 
                        label=f'Site Trend (Slope: {p_s[0]:.3f} Å²)')
                
                cov = np.cov(d_valid, v_valid)
                r_s = cov[0, 1] / (np.std(d_valid) * np.std(v_valid)) if (np.std(d_valid)*np.std(v_valid)) > 1e-6 else 0.0
                info_text = f"Site #{s+1} Details\nV₀: {res['site_v0'][s]:.3f} Å³\nCorr. R: {r_s:.3f}\nSlope: {p_s[0]:.3f} Å²"
                ax.text(0.04, 0.85, info_text, transform=ax.transAxes, fontsize=8.5, fontweight='bold',
                        bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.4'))

            ax.axhline(res['site_v0'][s], color='gray', ls=':', lw=1.2, alpha=0.7, label=f'V₀ = {res["site_v0"][s]:.3f} Å³')
            ax.set_title(rf"Individual Site {elem}#{s+1}: Distance vs Polyhedral Volume (d ~ V)")
            ax.legend(loc='lower right', fontsize=8.5)

        ax.set_xlabel("Displacement Distance d = |r(t) - r(0)| (Å)")
        ax.set_ylabel("Instantaneous Volume V (Å³)")
        ax.grid(True, linestyle='--', alpha=0.5)

    @staticmethod
    def plot_binned_mean_profile(fig, ax, res):
        """2. 绘制系综均值曲线与弥散度误差带"""
        d_all = res['all_dist_flat']
        v_all = res['all_vol_flat']

        if len(d_all) > 10:
            bins = np.linspace(np.min(d_all), np.max(d_all), 30)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            digitized = np.digitize(d_all, bins)
            bin_means, bin_stds, valid_centers = [], [], []
            for b_i in range(1, len(bins)):
                pts = v_all[digitized == b_i]
                if len(pts) > 0:
                    bin_means.append(np.mean(pts))
                    bin_stds.append(np.std(pts))
                    valid_centers.append(bin_centers[b_i - 1])

            valid_centers = np.array(valid_centers)
            bin_means = np.array(bin_means)
            bin_stds = np.array(bin_stds)

            ax.plot(valid_centers, bin_means, '-o', color='#0284c7', lw=2.2, markersize=5.0, label='Binned Mean Profile V̄(d)')
            ax.fill_between(valid_centers, bin_means - bin_stds, bin_means + bin_stds, color='#0284c7', alpha=0.25, label='Dispersion Band (± σ)')
            
            info_text = f"Correlation R : {res['r_corr_dv']:.3f}\nSlope dV/dd  : {res['slope_dv_dd']:.3f} Å²"
            ax.text(0.04, 0.85, info_text, transform=ax.transAxes, fontsize=9.0, fontweight='bold',
                    bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.5'))

        ax.set_title("Ensemble Mean Volume vs Distance Profile V̄(d)")
        ax.set_xlabel("Displacement Distance d (Å)")
        ax.set_ylabel("Mean Polyhedral Volume V̄ (Å³)")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8.5)

    @staticmethod
    def plot_time_evolution_and_strains(fig, ax_top, ax_bot, res, sel_site_idx):
        """3. 绘制多面体体积随时间演化与晶格呼吸/剪切应变响应"""
        t = res['time_ps']
        elem = res['targetElem']
        ligand = res['ligandElem']

        if sel_site_idx == 0:
            v_mean = res['mean_vol_t']
            v_std = res['std_vol_t']
            eps_vol = res['vol_strain_t']
            eta_shear = res['shear_strain_t']

            ax_top.plot(t, v_mean, color='#8b5cf6', lw=1.8, label=f'Mean Volume V̄(t) ({elem}-{ligand})')
            ax_top.fill_between(t, v_mean - v_std, v_mean + v_std, color='#8b5cf6', alpha=0.25, label='Dispersion (± σ)')
            ax_top.axhline(v_mean[0], color='gray', ls='--', lw=1.0, alpha=0.7, label=f'V₀ = {v_mean[0]:.3f} Å³')
            ax_top.set_title(f"Dynamic Polyhedral Volume Evolution V̄(t) [{elem} Sites]")
        else:
            s = sel_site_idx - 1
            v_s = res['vol_time_all'][:, s]
            v0_s = res['site_v0'][s]
            eps_vol = (v_s - v0_s) / v0_s * 100.0 if v0_s > 0 else np.zeros_like(v_s)
            eta_shear = np.abs(v_s - v0_s) / v0_s * 50.0 if v0_s > 0 else np.zeros_like(v_s)

            ax_top.plot(t, v_s, color='#8b5cf6', lw=1.8, label=f'Site Volume V(t) ({elem}#{s+1}-{ligand})')
            ax_top.axhline(v0_s, color='gray', ls='--', lw=1.0, alpha=0.7, label=f'V₀ = {v0_s:.3f} Å³')
            ax_top.set_title(rf"Individual Site {elem}#{s+1} Polyhedral Volume Evolution")

        ax_top.set_xlabel("Time (ps)")
        ax_top.set_ylabel("Volume V (Å³)")
        ax_top.grid(True, linestyle='--', alpha=0.5)
        ax_top.legend(loc='best', fontsize=8)

        ax_bot.plot(t, eps_vol, color='#e11d48', lw=1.6, label='Volumetric Strain ε_vol (%)')
        ax_bot.plot(t, eta_shear, color='#ca8a04', lw=1.5, label='Volume-derived Shear Proxy (%)')
        ax_bot.axhline(0, color='black', lw=0.8, alpha=0.6)
        ax_bot.set_title(rf"Coordination Strain & Lattice Breathing Dynamics")
        ax_bot.set_xlabel("Time (ps)")
        ax_bot.set_ylabel("Strain (%)")
        ax_bot.grid(True, linestyle='--', alpha=0.5)
        ax_bot.legend(loc='upper right', fontsize=8)

    @staticmethod
    def plot_strain_tensor_and_rotation(fig, ax_top, ax_bot, res):
        """5. Plot deformation-gradient volumetric/shear strain and rotation."""
        t = res['time_ps']
        vol = np.asarray(res.get('mean_tensor_vol_strain_t', []), dtype=float) * 100.0
        shear = np.asarray(res.get('mean_tensor_shear_t', []), dtype=float) * 100.0
        rot = np.asarray(res.get('mean_rotation_angle_t', []), dtype=float)

        valid_v = np.isfinite(vol)
        valid_s = np.isfinite(shear)
        if np.any(valid_v):
            ax_top.plot(t[valid_v], vol[valid_v], color='#e11d48', lw=1.7,
                        label='True volumetric strain (%)')
            ax_top.axhline(0.0, color='black', lw=0.8, alpha=0.6)
        if np.any(valid_s):
            ax_top.plot(t[valid_s], shear[valid_s], color='#0284c7', lw=1.6,
                        label='Deviatoric shear strain RMS (%)')
        ax_top.set_title("Deformation-Gradient True Strain Tensor")
        ax_top.set_xlabel("Time (ps)")
        ax_top.set_ylabel("Strain (%)")
        ax_top.grid(True, linestyle='--', alpha=0.5)
        if np.any(valid_v) or np.any(valid_s):
            ax_top.legend(loc='best', fontsize=8)
        else:
            ax_top.text(0.5, 0.5, "No Strain Tensor Data", ha='center', va='center',
                        transform=ax_top.transAxes, color='gray')

        valid_r = np.isfinite(rot)
        if np.any(valid_r):
            ax_bot.plot(t[valid_r], rot[valid_r], color='#8b5cf6', lw=1.7,
                        label='Rotation angle vs reference')
            ax_bot.axhline(0.0, color='black', lw=0.8, alpha=0.6)
        else:
            ax_bot.text(0.5, 0.5, "No Rotation Data", ha='center', va='center',
                        transform=ax_bot.transAxes, color='gray')
        ax_bot.set_title("Polyhedron Rotation Relative to Reference Frame")
        ax_bot.set_xlabel("Time (ps)")
        ax_bot.set_ylabel("Rotation Angle (deg)")
        ax_bot.grid(True, linestyle='--', alpha=0.5)
        if np.any(valid_r):
            ax_bot.legend(loc='best', fontsize=8)

    @staticmethod
    def plot_site_correlation_heatmap(fig, ax, res):
        """6. Plot per-site polyhedral-volume Pearson correlation matrix."""
        corr = np.asarray(res.get('site_volume_corr', []), dtype=float)
        if corr.ndim == 2 and corr.shape[0] > 0:
            image = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap='coolwarm', origin='lower')
            fig.colorbar(image, ax=ax, label='Pearson R')
            labels = [f"{res.get('targetElem', 'Site')}#{i+1}"
                      for i in range(corr.shape[0])]
            ticks = np.arange(corr.shape[0])
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
            ax.set_yticklabels(labels, fontsize=7)
            mean_corr = res.get('mean_inter_site_corr', 0.0)
            ax.set_title(f"Site Volume Correlation (mean off-diagonal R = {mean_corr:.3f})")
        else:
            ax.text(0.5, 0.5, "No Site Correlation Matrix",
                    ha='center', va='center', transform=ax.transAxes, color='gray')
            ax.set_title("Site Volume Correlation")
        ax.set_xlabel("Site ID")
        ax.set_ylabel("Site ID")

    @staticmethod
    def plot_breathing_fft(fig, ax, res):
        """4. 绘制多面体呼吸频域 FFT 谱"""
        elem = res['targetElem']
        ax.plot(res['freq_cm'], res['breathing_fft'], color='#10b981', lw=1.8, label='Polyhedral Breathing Mode FFT')
        ax.fill_between(res['freq_cm'], 0, res['breathing_fft'], color='#10b981', alpha=0.2)
        ax.set_title(rf"Polyhedral Lattice Breathing Vibrational Spectrum [{elem}]")
        ax.set_xlabel("Wavenumber ν (cm⁻¹)")
        ax.set_ylabel("Breathing Intensity (arb. units)")
        
        valid_peaks = res['freq_cm'][res['breathing_fft'] > np.max(res['breathing_fft']) * 0.05]
        max_limit = np.max(valid_peaks) + 100 if len(valid_peaks) > 0 else 800
        ax.set_xlim(0, max(800, max_limit))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', fontsize=8)
