import numpy as np
import mpl_toolkits.mplot3d  
import matplotlib.pyplot as plt

try:
    from scipy.ndimage import gaussian_filter
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

class AIMDPlotter:
    @staticmethod
    def plot_density(fig, ax, x, y, xlab, ylab):
        H, xedges, yedges = np.histogram2d(x, y, bins=50)
        xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0]-1)
        yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1]-1)
        sc = ax.scatter(x, y, c=H[xidx, yidx], cmap='jet', alpha=0.8, edgecolor='none')
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("Probability Density")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    @staticmethod
    def plot_energy(fig, ax, x, y, c, xlab, ylab):
        sort_idx = np.argsort(c)[::-1]
        sc = ax.scatter(x[sort_idx], y[sort_idx], c=c[sort_idx], cmap='jet', alpha=0.9, edgecolor='none')
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("Relative Energy \u0394E (eV)")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    @staticmethod
    def plot_2d_contour_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        x_margin = (np.max(x) - np.min(x)) * 0.05
        y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.0)
        H_smooth[H_smooth == 0] = 1e-10 
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        c = ax.contourf(X, Y, G, levels=20, cmap='jet', alpha=0.85)
        ax.contour(X, Y, G, levels=20, colors='k', linewidths=0.5, alpha=0.6)
        ax.plot(x, y, 'ko', markersize=1.5, alpha=0.3)
        cb = fig.colorbar(c, ax=ax)
        cb.set_label("Free Energy \u0394G (eV)")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    @staticmethod
    def plot_3d_surface_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove()
        ax3d = fig.add_subplot(111, projection='3d') 
        x_margin = (np.max(x) - np.min(x)) * 0.05
        y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.5)
        H_smooth[H_smooth == 0] = 1e-10
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        G[G > 1.5] = np.nan 
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        contours = ax3d.contour(X, Y, G, levels=80, cmap='jet', linewidths=1.5, alpha=1.0)            
        cb = fig.colorbar(contours, ax=ax3d, pad=0.1)
        cb.set_label("Free Energy \u0394G (eV)")
        ax3d.set_xlabel(xlab)
        ax3d.set_ylabel(ylab)
        ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=35, azim=45) 

    @staticmethod
    def plot_3d_surface_projections_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove()
        ax3d = fig.add_subplot(111, projection='3d')
        x_margin = (np.max(x) - np.min(x)) * 0.05
        y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.5)
        H_smooth[H_smooth == 0] = 1e-10
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        G_max = 1.5
        G_plot = np.copy(G)
        G_plot[G_plot > G_max] = np.nan
        G_contour = np.copy(G)
        G_contour[G_contour > G_max] = G_max
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        xmin, xmax = np.nanmin(X), np.nanmax(X)
        ymin, ymax = np.nanmin(Y), np.nanmax(Y)
        zmin, zmax = 0, G_max
        off_x = xmin - (xmax - xmin) * 0.05
        off_y = ymax + (ymax - ymin) * 0.05
        off_z = zmin - (zmax - zmin) * 0.1
        ax3d.plot_wireframe(X, Y, G_plot, color='royalblue', linewidth=0.8, rstride=2, cstride=2)
        c_z = ax3d.contourf(X, Y, G_contour, zdir='z', offset=off_z, cmap='jet', alpha=0.8, levels=20)
        ax3d.contourf(X, Y, G_contour, zdir='x', offset=off_x, cmap='jet', alpha=0.8, levels=20)
        ax3d.contourf(X, Y, G_contour, zdir='y', offset=off_y, cmap='jet', alpha=0.8, levels=20)
        ax3d.set_xlim(off_x, xmax)
        ax3d.set_ylim(ymin, off_y)
        ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(c_z, ax=ax3d, pad=0.1)
        cb.set_label("Free Energy \u0394G (eV)")
        ax3d.set_xlabel(xlab)
        ax3d.set_ylabel(ylab)
        ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=30, azim=-50) 

    @staticmethod
    def plot_3d_line_projections_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove()
        ax3d = fig.add_subplot(111, projection='3d')
        x_margin = (np.max(x) - np.min(x)) * 0.05
        y_margin = (np.max(y) - np.min(y)) * 0.05
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.5)
        H_smooth[H_smooth == 0] = 1e-10
        G = -8.617e-5 * T * np.log(H_smooth / np.max(H_smooth))
        G_max = 1.5
        G_plot = np.copy(G)
        G_plot[G_plot > G_max] = np.nan
        G_contour = np.copy(G)
        G_contour[G_contour > G_max] = G_max
        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        xmin, xmax = np.nanmin(X), np.nanmax(X)
        ymin, ymax = np.nanmin(Y), np.nanmax(Y)
        zmin, zmax = 0, G_max
        off_x = xmin - (xmax - xmin) * 0.05
        off_y = ymax + (ymax - ymin) * 0.05
        off_z = zmin - (zmax - zmin) * 0.1
        surf = ax3d.plot_surface(X, Y, G_plot, cmap='jet', edgecolor='royalblue', lw=0.5, rstride=2, cstride=2, alpha=0.3)
        ax3d.contour(X, Y, G_contour, zdir='z', offset=off_z, cmap='jet', levels=20, linewidths=1.2)
        ax3d.contour(X, Y, G_contour, zdir='x', offset=off_x, cmap='jet', levels=20, linewidths=1.2)
        ax3d.contour(X, Y, G_contour, zdir='y', offset=off_y, cmap='jet', levels=20, linewidths=1.2)
        ax3d.set_xlim(off_x, xmax)
        ax3d.set_ylim(ymin, off_y)
        ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(surf, ax=ax3d, pad=0.1)
        cb.set_label("Free Energy \u0394G (eV)")
        ax3d.set_xlabel(xlab)
        ax3d.set_ylabel(ylab)
        ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=30, azim=-50)

    @staticmethod
    def plot_1d_profile_fel(fig, ax, x, xlab, T=300):
        if not HAS_SCIPY: return
        kde = gaussian_kde(x, bw_method=0.1)
        raw_dens = np.clip(kde(x), 1e-12, None)
        raw_g = -8.617e-5 * T * np.log(raw_dens / np.max(raw_dens))
        sort_idx = np.argsort(raw_dens)
        ax.scatter(x[sort_idx], raw_g[sort_idx], c=raw_dens[sort_idx], cmap='jet', alpha=0.6, s=15, edgecolor='none', zorder=1)
        fig.colorbar(ax.collections[0], ax=ax).set_label("Probability Density")
        x_line = np.linspace(np.min(x), np.max(x), 200)
        line_g = -8.617e-5 * T * np.log(np.clip(kde(x_line), 1e-12, None) / np.max(raw_dens))
        ax.plot(x_line, line_g, '-', linewidth=2.5, color='#cc0000', zorder=2, label='KDE Fit Trend')
        ax.set_xlabel(xlab)
        ax.set_ylabel("Free Energy \u0394G (eV)")
        ax.grid(True)
        ax.legend(loc='upper right')

    # ====================================================
    # 🌟 高阶泛型多维景观图渲染底座 (FEL / PCA 深度兼容)
    # ====================================================
    @staticmethod
    def plot_landscape(fig, ax, x, y, c, xlab, ylab, style, T=300, is_energy_cmap=False):
        if 'Scatter' in style:
            if is_energy_cmap and c is not None:
                AIMDPlotter.plot_energy(fig, ax, x, y, c, xlab, ylab)
            else:
                AIMDPlotter.plot_density(fig, ax, x, y, xlab, ylab)
        elif '2D Contour' in style or '3D Surface' in style or '3D Proj. Surface' in style or '3D Line Proj.' in style or '1D Profile' in style:
            if not HAS_SCIPY:
                ax.set_title("⚠️ SciPy not installed. Cannot plot advanced landscape!")
                return
            if '2D Contour' in style:
                AIMDPlotter.plot_2d_contour_fel(fig, ax, x, y, xlab, ylab, T)
            elif '3D Surface' in style:
                AIMDPlotter.plot_3d_surface_fel(fig, ax, x, y, xlab, ylab, T)
            elif '3D Proj. Surface' in style:
                AIMDPlotter.plot_3d_surface_projections_fel(fig, ax, x, y, xlab, ylab, T)
            elif '3D Line Proj.' in style:
                AIMDPlotter.plot_3d_line_projections_fel(fig, ax, x, y, xlab, ylab, T)
            elif '1D Profile' in style:
                AIMDPlotter.plot_1d_profile_fel(fig, ax, x, xlab, T)