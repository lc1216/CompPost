import numpy as np
import mpl_toolkits.mplot3d  

try:
    from scipy.ndimage import gaussian_filter
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

class AIMDPlotter:
    @staticmethod
    def plot_poly_volume_evolution(fig, ax, time_ps, vol_mean, vol_std, elem_name, ligand_name):
        """🌟 绘制动态多面体体积随时间演化曲线 V(t) 与离散波动包络带"""
        valid = vol_mean > 0
        if not np.any(valid):
            ax.set_title("No polyhedra found. Check cutoff radius or ligand element.")
            return
            
        t = time_ps[valid]
        v = vol_mean[valid]
        s = vol_std[valid]
        
        ax.plot(t, v, color='#8b5cf6', lw=1.8, label=rf'Mean Volume $\langle V \rangle$ ({elem_name}-{ligand_name})')
        ax.fill_between(t, v - s, v + s, color='#8b5cf6', alpha=0.25, label=r'Dispersion ($\pm \sigma$)')
        ax.axhline(v[0], color='gray', ls='--', lw=1.0, alpha=0.7, label=rf'$V_0 = {v[0]:.3f}\ \mathrm{{\AA}}^3$')
        
        ax.set_title(rf"Dynamic Polyhedral Volume Evolution $\langle V(t) \rangle$ [{elem_name} Sites]")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel(r"Polyhedral Volume $V$ ($\mathrm{\AA}^3$)")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='best', fontsize=8)

    @staticmethod
    def plot_poly_strain_evolution(fig, ax, time_ps, vol_strain, shear_strain, baur_dist, elem_name):
        """🌟 绘制配位多面体体积应变、剪切应变与瞬时 Baur 畸变指数演化"""
        ax.plot(time_ps, vol_strain, color='#e11d48', lw=1.6, label=r'Volumetric Strain $\varepsilon_{\mathrm{vol}}$ (%)')
        ax.plot(time_ps, shear_strain * 100.0, color='#ca8a04', lw=1.5, label=r'Shear Strain $\eta_{\mathrm{shear}}$ (%)')
        
        ax2 = ax.twinx()
        ax2.plot(time_ps, baur_dist, color='#0284c7', lw=1.2, ls=':', label=r'Baur Distortion Index $D(t)$')
        ax2.set_ylabel("Distortion Index $D$", color='#0284c7')
        ax2.tick_params(axis='y', labelcolor='#0284c7')
        
        ax.axhline(0, color='black', lw=0.8, alpha=0.6)
        ax.set_title(rf"Polyhedral Coordination Strain & Distortion Dynamics [{elem_name}]")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("Coordination Strain (%)")
        ax.grid(True, linestyle='--', alpha=0.5)
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=8)

    @staticmethod
    def plot_haven_comparison(fig, ax, time_ps, msd_tracer, msd_col, fit_tracer, fit_col, hr, elem_name):
        ax.plot(time_ps, msd_tracer, color='#111827', lw=1.8, label=f'Tracer MSD ({elem_name}*)')
        ax.plot(time_ps, msd_col, color='#0284c7', lw=1.8, label=r'Collective MSD ($\sigma$)')
        
        if len(fit_tracer) == len(time_ps):
            ax.plot(time_ps, fit_tracer, color='#111827', ls='--', lw=1.2, label='Fit Tracer')
            ax.plot(time_ps, fit_col, color='#0284c7', ls='--', lw=1.2, label='Fit Collective')
            
        mechanism = "Knock-on / Correlated" if hr < 0.85 else ("Anti-correlated" if hr > 1.15 else "Independent Hopping")
        info_box = f"Haven Ratio $H_R$: {hr:.3f}\nMechanism: {mechanism}"
        ax.text(0.04, 0.82, info_box, transform=ax.transAxes, fontsize=8.5, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.4'))
        
        ax.set_title(r"Tracer ($D^*$) vs Collective ($D_\sigma$) Transport Dynamics")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel(r"MSD ($\mathrm{\AA}^2$)")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8)

    @staticmethod
    def plot_vacf(fig, ax, time_vacf_ps, vacf_curve, elem_name):
        ax.plot(time_vacf_ps, vacf_curve, color='#0284c7', lw=1.8, label=f'{elem_name} Normalized VACF')
        ax.axhline(0, color='gray', linestyle='--', lw=1.0, alpha=0.7)
        ax.set_title("Velocity Autocorrelation Function (VACF)")
        ax.set_xlabel("Correlation Lag Time (ps)")
        ax.set_ylabel(r"Normalized $C_v(t) / C_v(0)$")
        ax.set_xlim(0, max(0.5, time_vacf_ps[-1]))
        ax.set_ylim(min(-0.5, np.min(vacf_curve) - 0.1), 1.05)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    @staticmethod
    def plot_vdos(fig, ax, freq_cm, vdos_curve, elem_name):
        ax.plot(freq_cm, vdos_curve, color='#e64980', lw=1.8, label=f'{elem_name} Phonon VDOS')
        ax.fill_between(freq_cm, 0, vdos_curve, color='#e64980', alpha=0.25)
        ax.set_title("Vibrational Density of States (VDOS / Phonon Spectrum)")
        ax.set_xlabel(r"Wavenumber $\nu$ (cm$^{-1}$)")
        ax.set_ylabel("VDOS (arb. units)")
        
        cutoff_idx = np.where(vdos_curve > np.max(vdos_curve) * 0.05)[0]
        max_f = freq_cm[cutoff_idx[-1]] if len(cutoff_idx) > 0 else 1200
        ax.set_xlim(0, max(1200, max_f + 100))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    @staticmethod
    def plot_density(fig, ax, x, y, xlab, ylab):
        H, xedges, yedges = np.histogram2d(x, y, bins=50)
        xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0]-1)
        yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1]-1)
        sc = ax.scatter(x, y, c=H[xidx, yidx], cmap='jet', alpha=0.8, edgecolor='none')
        cb = fig.colorbar(sc, ax=ax); cb.set_label("Probability Density")
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)

    @staticmethod
    def plot_energy(fig, ax, x, y, c, xlab, ylab):
        sort_idx = np.argsort(c)[::-1]
        sc = ax.scatter(x[sort_idx], y[sort_idx], c=c[sort_idx], cmap='jet', alpha=0.9, edgecolor='none')
        cb = fig.colorbar(sc, ax=ax); cb.set_label(r"Relative Energy $\Delta E$ (eV)")
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)

    @staticmethod
    def plot_2d_contour_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        x_margin = (np.max(x) - np.min(x)) * 0.05; y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(x, y, bins=50, density=True, range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]])
        H_smooth = gaussian_filter(H.T, sigma=1.0); H_smooth[H_smooth == 0] = 1e-10 
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        c = ax.contourf(X, Y, G, levels=20, cmap='jet', alpha=0.85)
        ax.contour(X, Y, G, levels=20, colors='k', linewidths=0.5, alpha=0.6)
        cb = fig.colorbar(c, ax=ax); cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)

    @staticmethod
    def plot_3d_surface_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove(); ax3d = fig.add_subplot(111, projection='3d') 
        x_margin = (np.max(x) - np.min(x)) * 0.05; y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(x, y, bins=50, density=True, range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]])
        H_smooth = gaussian_filter(H.T, sigma=1.5); H_smooth[H_smooth == 0] = 1e-10
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth)); G[G > 1.5] = np.nan 
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        contours = ax3d.contour(X, Y, G, levels=80, cmap='jet', linewidths=1.5, alpha=1.0)            
        cb = fig.colorbar(contours, ax=ax3d, pad=0.1); cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax3d.set_xlabel(xlab); ax3d.set_ylabel(ylab); ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=35, azim=45) 

    @staticmethod
    def plot_3d_surface_projections_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove(); ax3d = fig.add_subplot(111, projection='3d')
        x_margin = (np.max(x) - np.min(x)) * 0.05; y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(x, y, bins=50, density=True, range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]])
        H_smooth = gaussian_filter(H.T, sigma=1.5); H_smooth[H_smooth == 0] = 1e-10
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        G_max = 1.5; G_plot = np.copy(G); G_plot[G_plot > G_max] = np.nan; G_contour = np.copy(G); G_contour[G_contour > G_max] = G_max
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        xmin, xmax = np.nanmin(X), np.nanmax(X); ymin, ymax = np.nanmin(Y), np.nanmax(Y); zmin, zmax = 0, G_max
        off_x = xmin - (xmax - xmin) * 0.05; off_y = ymax + (ymax - ymin) * 0.05; off_z = zmin - (zmax - zmin) * 0.1
        ax3d.plot_wireframe(X, Y, G_plot, color='royalblue', linewidth=0.8, rstride=2, cstride=2)
        c_z = ax3d.contourf(X, Y, G_contour, zdir='z', offset=off_z, cmap='jet', alpha=0.8, levels=20)
        ax3d.contourf(X, Y, G_contour, zdir='x', offset=off_x, cmap='jet', alpha=0.8, levels=20)
        ax3d.contourf(X, Y, G_contour, zdir='y', offset=off_y, cmap='jet', alpha=0.8, levels=20)
        ax3d.set_xlim(off_x, xmax); ax3d.set_ylim(ymin, off_y); ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(c_z, ax=ax3d, pad=0.1); cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax3d.set_xlabel(xlab); ax3d.set_ylabel(ylab); ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=30, azim=-50) 

    @staticmethod
    def plot_3d_line_projections_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove(); ax3d = fig.add_subplot(111, projection='3d')
        x_margin = (np.max(x) - np.min(x)) * 0.05; y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(x, y, bins=50, density=True, range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]])
        H_smooth = gaussian_filter(H.T, sigma=1.5); H_smooth[H_smooth == 0] = 1e-10
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        G_max = 1.5; G_plot = np.copy(G); G_plot[G_plot > G_max] = np.nan; G_contour = np.copy(G); G_contour[G_contour > G_max] = G_max
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        xmin, xmax = np.nanmin(X), np.nanmax(X); ymin, ymax = np.nanmin(Y), np.nanmax(Y); zmin, zmax = 0, G_max
        off_x = xmin - (xmax - xmin) * 0.05; off_y = ymax + (ymax - ymin) * 0.05; off_z = zmin - (zmax - zmin) * 0.1
        surf = ax3d.plot_surface(X, Y, G_plot, cmap='jet', edgecolor='royalblue', lw=0.5, rstride=2, cstride=2, alpha=0.3)
        ax3d.contour(X, Y, G_contour, zdir='z', offset=off_z, cmap='jet', levels=20, linewidths=1.2)
        ax3d.contour(X, Y, G_contour, zdir='x', offset=off_x, cmap='jet', levels=20, linewidths=1.2)
        ax3d.contour(X, Y, G_contour, zdir='y', offset=off_y, cmap='jet', levels=20, linewidths=1.2)
        ax3d.set_xlim(off_x, xmax); ax3d.set_ylim(ymin, off_y); ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(surf, ax=ax3d, pad=0.1); cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax3d.set_xlabel(xlab); ax3d.set_ylabel(ylab); ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=30, azim=-50)

    @staticmethod
    def plot_1d_profile_fel(fig, ax, x, xlab, T=300):
        if not HAS_SCIPY: return
        kde = gaussian_kde(x, bw_method=0.1); raw_dens = np.clip(kde(x), 1e-12, None)
        raw_g = -8.617e-5 * T * np.log(raw_dens / np.max(raw_dens)); sort_idx = np.argsort(raw_dens)
        ax.scatter(x[sort_idx], raw_g[sort_idx], c=raw_dens[sort_idx], cmap='jet', alpha=0.6, s=15, edgecolor='none', zorder=1)
        fig.colorbar(ax.collections[0], ax=ax).set_label("Probability Density")
        x_line = np.linspace(np.min(x), np.max(x), 200); line_g = -8.617e-5 * T * np.log(np.clip(kde(x_line), 1e-12, None) / np.max(raw_dens))
        ax.plot(x_line, line_g, '-', linewidth=2.5, color='#cc0000', zorder=2, label='KDE Fit Trend')
        ax.set_xlabel(xlab); ax.set_ylabel(r"Free Energy $\Delta G$ (eV)"); ax.grid(True); ax.legend(loc='upper right')