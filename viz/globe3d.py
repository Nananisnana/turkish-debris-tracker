"""3D Dünya küresi + uydu yörüngeleri + çöp bulutu görselleştirmesi."""

import numpy as np
import plotly.graph_objects as go
from config import EARTH_RADIUS_KM, SAT_COLORS, RED


def create_earth_sphere():
    """3D Dünya küresi mesh'i oluştur."""
    u = np.linspace(0, 2 * np.pi, 80)
    v = np.linspace(0, np.pi, 40)

    x = EARTH_RADIUS_KM * np.outer(np.cos(u), np.sin(v))
    y = EARTH_RADIUS_KM * np.outer(np.sin(u), np.sin(v))
    z = EARTH_RADIUS_KM * np.outer(np.ones(np.size(u)), np.cos(v))

    # Basit kara/deniz renk haritası
    colorscale = [
        [0, '#0a2a5e'],
        [0.3, '#0d3d7a'],
        [0.5, '#1a6b3a'],
        [0.7, '#2d8a4e'],
        [0.85, '#8B7355'],
        [1.0, '#0d3d7a']
    ]

    earth = go.Surface(
        x=x, y=y, z=z,
        colorscale=colorscale,
        surfacecolor=np.random.RandomState(42).rand(*x.shape),
        showscale=False,
        opacity=0.9,
        hoverinfo='skip',
        name='Dünya'
    )
    return earth


def create_orbit_trace(positions, name, color=None):
    """Uydu yörüngesi çizgisi oluştur.

    Args:
        positions: Nx3 numpy array (km cinsinden ECI pozisyonları)
        name: Uydu adı
        color: Çizgi rengi
    """
    if len(positions) == 0:
        return None

    color = color or SAT_COLORS.get(name, "#ffffff")

    trace = go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='lines',
        name=name,
        line=dict(color=color, width=2),
        hoverinfo='name',
    )
    return trace


def create_satellite_marker(position, name, color=None):
    """Uydu pozisyon işaretçisi oluştur."""
    color = color or SAT_COLORS.get(name, "#ffffff")

    marker = go.Scatter3d(
        x=[position[0]],
        y=[position[1]],
        z=[position[2]],
        mode='markers+text',
        name=name,
        marker=dict(size=6, color=color, symbol='diamond'),
        text=[name],
        textposition='top center',
        textfont=dict(size=9, color=color),
        hovertemplate=f'<b>{name}</b><br>X: %{{x:.0f}} km<br>Y: %{{y:.0f}} km<br>Z: %{{z:.0f}} km<extra></extra>',
    )
    return marker


def create_debris_cloud(debris_positions, debris_sizes=None):
    """Çöp bulutu scatter noktaları oluştur.

    Args:
        debris_positions: Nx3 numpy array
        debris_sizes: Opsiyonel boyut array'i (cm cinsinden)
    """
    if len(debris_positions) == 0:
        return None

    sizes = 2 + (debris_sizes / 10.0) if debris_sizes is not None else np.full(len(debris_positions), 2.5)

    cloud = go.Scatter3d(
        x=debris_positions[:, 0],
        y=debris_positions[:, 1],
        z=debris_positions[:, 2],
        mode='markers',
        name='Uzay Çöpü',
        marker=dict(
            size=sizes,
            color=RED,
            opacity=0.5,
            symbol='circle',
        ),
        hovertemplate='<b>Uzay Çöpü</b><br>X: %{x:.0f} km<br>Y: %{y:.0f} km<br>Z: %{z:.0f} km<extra></extra>',
    )
    return cloud


def create_conjunction_marker(position, sat_name, debris_id, distance_km):
    """Yakın geçiş noktasını işaretle."""
    marker = go.Scatter3d(
        x=[position[0]],
        y=[position[1]],
        z=[position[2]],
        mode='markers',
        name=f'⚠️ Yakın Geçiş',
        marker=dict(size=12, color='#ffaa00', symbol='x', line=dict(width=2, color='white')),
        hovertemplate=(
            f'<b>⚠️ ÇARPIŞMA UYARISI</b><br>'
            f'Uydu: {sat_name}<br>'
            f'Çöp: {debris_id}<br>'
            f'Mesafe: {distance_km:.1f} km<extra></extra>'
        ),
    )
    return marker


def build_globe_figure(earth, traces, title="Türk Uyduları ve Uzay Çöpü Haritası"):
    """Tüm trace'leri birleştirip figure oluştur."""
    all_traces = [earth] + [t for t in traces if t is not None]

    fig = go.Figure(data=all_traces)

    fig.update_layout(
        title=dict(
            text=f"☾ ★ {title}",
            font=dict(size=18, color='white'),
            x=0.5,
        ),
        scene=dict(
            xaxis=dict(visible=False, range=[-50000, 50000]),
            yaxis=dict(visible=False, range=[-50000, 50000]),
            zaxis=dict(visible=False, range=[-50000, 50000]),
            bgcolor='#000011',
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=0.8),
                up=dict(x=0, y=0, z=1),
            ),
        ),
        paper_bgcolor='#000011',
        plot_bgcolor='#000011',
        font=dict(color='white'),
        showlegend=True,
        legend=dict(
            bgcolor='rgba(10,10,46,0.8)',
            bordercolor='#1a1a5e',
            borderwidth=1,
            font=dict(color='white', size=10),
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        height=700,
    )

    return fig
