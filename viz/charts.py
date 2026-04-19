"""2D grafikler - mesafe-zaman, risk haritası vb."""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from config import RED, WHITE, BG_DARK


def distance_time_chart(times, distances, sat_name, debris_id, threshold_km=50):
    """Mesafe-zaman grafiği oluştur."""
    fig = go.Figure()

    # Mesafe çizgisi
    fig.add_trace(go.Scatter(
        x=times,
        y=distances,
        mode='lines',
        name='Mesafe',
        line=dict(color='#00ccff', width=2),
        fill='tozeroy',
        fillcolor='rgba(0,204,255,0.1)',
    ))

    # Tehlike eşiği çizgisi
    fig.add_hline(
        y=5, line_dash="dash", line_color=RED,
        annotation_text="⛔ TEHLİKE (5 km)", annotation_position="top right",
        annotation_font_color=RED,
    )

    # Uyarı eşiği
    fig.add_hline(
        y=20, line_dash="dot", line_color="#ffaa00",
        annotation_text="⚠️ UYARI (20 km)", annotation_position="top right",
        annotation_font_color="#ffaa00",
    )

    # En yakın nokta işareti
    min_idx = np.argmin(distances)
    fig.add_trace(go.Scatter(
        x=[times[min_idx]],
        y=[distances[min_idx]],
        mode='markers+text',
        name='En Yakın Geçiş',
        marker=dict(size=12, color=RED, symbol='star'),
        text=[f'{distances[min_idx]:.1f} km'],
        textposition='top center',
        textfont=dict(color=RED),
    ))

    fig.update_layout(
        title=f"📏 {sat_name} ↔ {debris_id} Mesafe Değişimi",
        xaxis_title="Zaman",
        yaxis_title="Mesafe (km)",
        paper_bgcolor=BG_DARK,
        plot_bgcolor='#0d0d35',
        font=dict(color=WHITE),
        height=400,
        xaxis=dict(gridcolor='#1a1a5e'),
        yaxis=dict(gridcolor='#1a1a5e', rangemode='tozero'),
    )

    return fig


def risk_heatmap(sat_names, debris_ids, risk_matrix):
    """Risk ısı haritası oluştur.

    Args:
        sat_names: Uydu isimleri listesi
        debris_ids: Çöp kimlikleri listesi (en riskli N tanesi)
        risk_matrix: 2D numpy array (uydular x çöp)
    """
    fig = go.Figure(data=go.Heatmap(
        z=risk_matrix,
        x=debris_ids,
        y=sat_names,
        colorscale=[
            [0, '#00cc44'],      # Güvenli
            [0.3, '#88cc00'],
            [0.5, '#ffaa00'],    # Uyarı
            [0.8, '#ff4400'],
            [1.0, RED],          # Tehlike
        ],
        colorbar=dict(
            title="Risk",
            ticktext=["Düşük", "Orta", "Yüksek"],
            tickvals=[0.15, 0.5, 0.85],
        ),
        hovertemplate='Uydu: %{y}<br>Çöp: %{x}<br>Risk: %{z:.2f}<extra></extra>',
    ))

    fig.update_layout(
        title="🔥 Çarpışma Risk Haritası",
        xaxis_title="Uzay Çöpü",
        yaxis_title="Türk Uyduları",
        paper_bgcolor=BG_DARK,
        plot_bgcolor='#0d0d35',
        font=dict(color=WHITE),
        height=500,
    )

    return fig


def maneuver_diagram(outbound_plan):
    """Hohmann manevra diyagramı oluştur."""
    fig = go.Figure()

    # Mevcut yörünge (daire)
    theta = np.linspace(0, 2*np.pi, 100)
    r1 = outbound_plan["r1_km"] if "r1_km" in outbound_plan else 7000
    r2 = outbound_plan["r2_km"] if "r2_km" in outbound_plan else 7010

    fig.add_trace(go.Scatter(
        x=r1 * np.cos(theta), y=r1 * np.sin(theta),
        mode='lines', name=f'Mevcut Yörünge ({r1-6371:.0f} km)',
        line=dict(color='#00ccff', width=2),
    ))

    # Hedef yörünge
    fig.add_trace(go.Scatter(
        x=r2 * np.cos(theta), y=r2 * np.sin(theta),
        mode='lines', name=f'Hedef Yörünge ({r2-6371:.0f} km)',
        line=dict(color='#00ff66', width=2, dash='dash'),
    ))

    # Transfer yörüngesi (elips - yarım)
    a = (r1 + r2) / 2
    e = abs(r2 - r1) / (r1 + r2)
    theta_transfer = np.linspace(0, np.pi, 50)
    r_transfer = a * (1 - e**2) / (1 + e * np.cos(theta_transfer))
    fig.add_trace(go.Scatter(
        x=r_transfer * np.cos(theta_transfer),
        y=r_transfer * np.sin(theta_transfer),
        mode='lines', name='Transfer Yörüngesi',
        line=dict(color='#ffaa00', width=3),
    ))

    # Dünya
    fig.add_trace(go.Scatter(
        x=6371 * np.cos(theta) * 0.3,
        y=6371 * np.sin(theta) * 0.3,
        mode='lines', fill='toself',
        fillcolor='#0d3d7a', line=dict(color='#1a6b3a'),
        name='Dünya', hoverinfo='skip',
    ))

    # Yanma noktaları
    fig.add_trace(go.Scatter(
        x=[r1], y=[0],
        mode='markers+text', name='🔥 Yanma 1',
        marker=dict(size=15, color=RED, symbol='triangle-up'),
        text=['Yanma 1'], textposition='top center',
    ))

    fig.add_trace(go.Scatter(
        x=[-r2], y=[0],
        mode='markers+text', name='🔥 Yanma 2',
        marker=dict(size=15, color='#ff6600', symbol='triangle-up'),
        text=['Yanma 2'], textposition='top center',
    ))

    fig.update_layout(
        title="🚀 Hohmann Transfer Manevra Diyagramı",
        paper_bgcolor=BG_DARK,
        plot_bgcolor='#000011',
        font=dict(color=WHITE),
        xaxis=dict(visible=False, scaleanchor='y'),
        yaxis=dict(visible=False),
        showlegend=True,
        height=500,
        legend=dict(bgcolor='rgba(10,10,46,0.8)', bordercolor='#1a1a5e'),
    )

    return fig
