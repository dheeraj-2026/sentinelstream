"""Design token definitions and responsive breakpoints for the SentinelStream multi-theme system."""
from __future__ import annotations

from dataclasses import dataclass

FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Theme:
    """Complete visual and chart token specification for a workspace theme."""

    key: str
    name: str
    description: str
    is_dark: bool

    # Surfaces & hairlines
    canvas_bg: str
    sidebar_bg: str
    card_bg: str
    elevated_bg: str
    hover_bg: str
    border: str
    border_strong: str

    # Typography
    text_primary: str
    text_secondary: str
    text_muted: str

    # Primary & neutral accents
    accent: str
    accent_soft: str
    accent_secondary: str
    neutral_bar: str
    anchor_bar: str
    anchor_border: str

    # Strict semantic palette (OK / Warning / Fraud-Alert)
    ok: str
    ok_bg: str
    ok_border: str
    warn: str
    warn_bg: str
    warn_border: str
    alert: str
    alert_bg: str
    alert_border: str

    # Gauge zone fills
    gauge_ok_bg: str
    gauge_warn_bg: str
    gauge_alert_bg: str

    # Plotly layout tokens
    plotly_template: str
    grid_color: str
    axis_line: str
    hover_card_bg: str
    hover_card_border: str
    heatmap_low: str
    heatmap_high: str
    colorway: tuple[str, ...]


WARM_LEDGER = Theme(
    key="warm_ledger",
    name="Warm Ledger",
    description="Editorial warm cream surfaces with sand hairlines and terracotta accents",
    is_dark=False,
    canvas_bg="#F5F0E6",
    sidebar_bg="#EDE6D8",
    card_bg="#FCFBF7",
    elevated_bg="#F3ECE0",
    hover_bg="#EAE1D0",
    border="#DDD4C4",
    border_strong="#C7BBA6",
    text_primary="#1F1D1A",
    text_secondary="#4A443B",
    text_muted="#665E52",
    accent="#9A4B2C",
    accent_soft="rgba(154, 75, 44, 0.12)",
    accent_secondary="#7C3A21",
    neutral_bar="#D8CEBC",
    anchor_bar="#8C8273",
    anchor_border="#665E52",
    ok="#166534",
    ok_bg="#EAF3EC",
    ok_border="#B7D7BF",
    warn="#B45309",
    warn_bg="#FBF1E1",
    warn_border="#E9C893",
    alert="#B91C1C",
    alert_bg="#FAEDED",
    alert_border="#E8BABA",
    gauge_ok_bg="rgba(22, 101, 52, 0.14)",
    gauge_warn_bg="rgba(180, 83, 9, 0.16)",
    gauge_alert_bg="rgba(185, 28, 28, 0.15)",
    plotly_template="plotly_white",
    grid_color="#E5DDD0",
    axis_line="#CFC4B0",
    hover_card_bg="#FCFBF7",
    hover_card_border="#C7BBA6",
    heatmap_low="#F6F1E7",
    heatmap_high="#E9D2C5",
    colorway=("#9A4B2C", "#665E52", "#166534", "#B45309", "#B91C1C"),
)

OBSIDIAN_OPS = Theme(
    key="obsidian_ops",
    name="Obsidian Ops",
    description="Deep carbon surfaces with slate-blue operational accents",
    is_dark=True,
    canvas_bg="#0B0F14",
    sidebar_bg="#0E131A",
    card_bg="#11161D",
    elevated_bg="#161C25",
    hover_bg="#1B2330",
    border="#1E2733",
    border_strong="#2C3849",
    text_primary="#F1F5F9",
    text_secondary="#94A3B8",
    text_muted="#64748B",
    accent="#3B82F6",
    accent_soft="rgba(59, 130, 246, 0.14)",
    accent_secondary="#60A5FA",
    neutral_bar="#232D3B",
    anchor_bar="#475569",
    anchor_border="#64748B",
    ok="#10B981",
    ok_bg="rgba(16, 185, 129, 0.10)",
    ok_border="rgba(16, 185, 129, 0.28)",
    warn="#F59E0B",
    warn_bg="rgba(245, 158, 11, 0.10)",
    warn_border="rgba(245, 158, 11, 0.28)",
    alert="#E11D48",
    alert_bg="rgba(225, 29, 72, 0.11)",
    alert_border="rgba(225, 29, 72, 0.32)",
    gauge_ok_bg="rgba(16, 185, 129, 0.18)",
    gauge_warn_bg="rgba(245, 158, 11, 0.18)",
    gauge_alert_bg="rgba(225, 29, 72, 0.18)",
    plotly_template="plotly_dark",
    grid_color="#1A222D",
    axis_line="#263140",
    hover_card_bg="#161C25",
    hover_card_border="#2C3849",
    heatmap_low="#131922",
    heatmap_high="#1D3557",
    colorway=("#3B82F6", "#64748B", "#10B981", "#F59E0B", "#E11D48"),
)

PAPER_SLATE = Theme(
    key="paper_slate",
    name="Paper Slate",
    description="Crisp institutional light surfaces with slate hairlines",
    is_dark=False,
    canvas_bg="#F8FAFC",
    sidebar_bg="#F1F5F9",
    card_bg="#FFFFFF",
    elevated_bg="#F8FAFC",
    hover_bg="#F1F5F9",
    border="#E2E8F0",
    border_strong="#CBD5E1",
    text_primary="#0F172A",
    text_secondary="#475569",
    text_muted="#64748B",
    accent="#2563EB",
    accent_soft="rgba(37, 99, 235, 0.10)",
    accent_secondary="#1D4ED8",
    neutral_bar="#CBD5E1",
    anchor_bar="#64748B",
    anchor_border="#475569",
    ok="#059669",
    ok_bg="#ECFDF5",
    ok_border="#A7F3D0",
    warn="#D97706",
    warn_bg="#FFFBEB",
    warn_border="#FDE68A",
    alert="#DC2626",
    alert_bg="#FEF2F2",
    alert_border="#FECACA",
    gauge_ok_bg="rgba(5, 150, 105, 0.15)",
    gauge_warn_bg="rgba(217, 119, 6, 0.16)",
    gauge_alert_bg="rgba(220, 38, 38, 0.15)",
    plotly_template="plotly_white",
    grid_color="#E2E8F0",
    axis_line="#CBD5E1",
    hover_card_bg="#FFFFFF",
    hover_card_border="#CBD5E1",
    heatmap_low="#F8FAFC",
    heatmap_high="#DBEAFE",
    colorway=("#2563EB", "#64748B", "#059669", "#D97706", "#DC2626"),
)

QUANT_TERMINAL = Theme(
    key="quant_terminal",
    name="Quant Terminal",
    description="Charcoal desk surfaces with warm tungsten and steel-teal accents",
    is_dark=True,
    canvas_bg="#0D0E11",
    sidebar_bg="#111317",
    card_bg="#14161B",
    elevated_bg="#191C22",
    hover_bg="#1F232B",
    border="#252932",
    border_strong="#343A46",
    text_primary="#ECEEF2",
    text_secondary="#A0A6B5",
    text_muted="#6E7485",
    accent="#E5A93C",
    accent_soft="rgba(229, 169, 60, 0.14)",
    accent_secondary="#2DD4BF",
    neutral_bar="#262B35",
    anchor_bar="#525866",
    anchor_border="#7C8599",
    ok="#2DD4BF",
    ok_bg="rgba(45, 212, 191, 0.10)",
    ok_border="rgba(45, 212, 191, 0.28)",
    warn="#E5A93C",
    warn_bg="rgba(229, 169, 60, 0.11)",
    warn_border="rgba(229, 169, 60, 0.30)",
    alert="#F43F5E",
    alert_bg="rgba(244, 63, 94, 0.11)",
    alert_border="rgba(244, 63, 94, 0.32)",
    gauge_ok_bg="rgba(45, 212, 191, 0.17)",
    gauge_warn_bg="rgba(229, 169, 60, 0.18)",
    gauge_alert_bg="rgba(244, 63, 94, 0.18)",
    plotly_template="plotly_dark",
    grid_color="#1D2028",
    axis_line="#2C303B",
    hover_card_bg="#181B21",
    hover_card_border="#343A46",
    heatmap_low="#15181E",
    heatmap_high="#3D2F18",
    colorway=("#E5A93C", "#2DD4BF", "#7C8599", "#D97706", "#F43F5E"),
)

THEMES: dict[str, Theme] = {
    WARM_LEDGER.name: WARM_LEDGER,
    OBSIDIAN_OPS.name: OBSIDIAN_OPS,
    PAPER_SLATE.name: PAPER_SLATE,
    QUANT_TERMINAL.name: QUANT_TERMINAL,
}
_THEMES_BY_KEY: dict[str, Theme] = {t.key: t for t in THEMES.values()}

THEME_NAMES: list[str] = list(THEMES.keys())
DEFAULT_THEME_NAME: str = WARM_LEDGER.name


def get_theme(name_or_key: str | None = None) -> Theme:
    """Resolve a theme by display name or snake_case key, defaulting to Warm Ledger."""
    if not name_or_key:
        return WARM_LEDGER
    if name_or_key in THEMES:
        return THEMES[name_or_key]
    if name_or_key in _THEMES_BY_KEY:
        return _THEMES_BY_KEY[name_or_key]
    return WARM_LEDGER


def theme_css_variables(theme: Theme) -> str:
    """Render CSS custom properties for workspace surfaces and Glide Data Grid tables."""
    color_scheme = "dark" if theme.is_dark else "light"
    return f"""
        color-scheme: {color_scheme};
        --ss-font-sans: {FONT_SANS};
        --ss-font-mono: {FONT_MONO};
        --ss-bg: {theme.canvas_bg};
        --ss-canvas-bg: {theme.canvas_bg};
        --ss-sidebar-bg: {theme.sidebar_bg};
        --ss-card-bg: {theme.card_bg};
        --ss-elevated-bg: {theme.elevated_bg};
        --ss-hover-bg: {theme.hover_bg};
        --ss-border: {theme.border};
        --ss-border-strong: {theme.border_strong};
        --ss-text-primary: {theme.text_primary};
        --ss-text-secondary: {theme.text_secondary};
        --ss-text-muted: {theme.text_muted};
        --ss-accent: {theme.accent};
        --ss-accent-soft: {theme.accent_soft};
        --ss-accent-secondary: {theme.accent_secondary};
        --ss-anchor-bar: {theme.anchor_bar};
        --ss-anchor-border: {theme.anchor_border};
        --ss-ok: {theme.ok};
        --ss-ok-bg: {theme.ok_bg};
        --ss-ok-border: {theme.ok_border};
        --ss-warn: {theme.warn};
        --ss-warn-bg: {theme.warn_bg};
        --ss-warn-border: {theme.warn_border};
        --ss-alert: {theme.alert};
        --ss-alert-bg: {theme.alert_bg};
        --ss-alert-border: {theme.alert_border};

        /* Streamlit / Glide Data Grid tokens */
        --gdg-bg-cell: {theme.card_bg};
        --gdg-bg-cell-medium: {theme.elevated_bg};
        --gdg-bg-header: {theme.elevated_bg};
        --gdg-bg-header-has-focus: {theme.hover_bg};
        --gdg-bg-header-hovered: {theme.hover_bg};
        --gdg-bg-bubble: {theme.elevated_bg};
        --gdg-bg-bubble-selected: {theme.accent_soft};
        --gdg-bg-search-result: {theme.accent_soft};
        --gdg-border-color: {theme.border};
        --gdg-horizontal-border-color: {theme.border};
        --gdg-text-dark: {theme.text_primary};
        --gdg-text-medium: {theme.text_secondary};
        --gdg-text-light: {theme.text_muted};
        --gdg-text-bubble: {theme.text_primary};
        --gdg-text-header: {theme.text_secondary};
        --gdg-text-header-selected: {theme.text_primary};
        --gdg-accent-color: {theme.accent};
        --gdg-accent-light: {theme.accent_soft};
        --gdg-font-family: {FONT_MONO};
    """


def responsive_layout_css() -> str:
    """Sticky header, anchor suppression, scrollbar prevention, and responsive breakpoints."""
    return """
        /* Opaque theme-matched sticky header — prevents scroll bleed-through behind Deploy toolbar */
        [data-testid="stHeader"] {
            background-color: var(--ss-bg) !important;
            border-bottom: 1px solid var(--ss-border) !important;
        }

        /* Suppress default Streamlit heading anchor chain icons */
        [data-testid="stHeaderActionElements"],
        .stMarkdown a.header-anchor,
        [data-testid="stMarkdownContainer"] h1 a,
        [data-testid="stMarkdownContainer"] h2 a,
        [data-testid="stMarkdownContainer"] h3 a,
        [data-testid="stMarkdownContainer"] h4 a {
            display: none !important;
        }

        /* Eliminate stray vertical scrollbars on all Streamlit 1.68 Plotly wrappers */
        [data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]),
        [data-testid="stFullScreenFrame"]:has([data-testid="stPlotlyChart"]) {
            overflow: hidden !important;
        }
        [data-testid="stPlotlyChart"] {
            padding: 0 !important;
            contain: none !important;
            height: auto !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }
        [data-testid="stPlotlyChart"] > div,
        [data-testid="stPlotlyChart"] .js-plotly-plot,
        [data-testid="stPlotlyChart"] .plot-container,
        [data-testid="stPlotlyChart"] .svg-container {
            overflow: hidden !important;
        }

        @media (max-width: 900px) {
            [data-testid="stMainBlockContainer"],
            .main .block-container {
                padding-top: 3.35rem !important;
                padding-left: 1.15rem !important;
                padding-right: 1.15rem !important;
            }
            .ss-cmd-bar {
                flex-direction: column;
                align-items: flex-start;
                gap: 10px;
                padding: 12px 14px;
            }
            .ss-cmd-right {
                width: 100%;
                justify-content: flex-start;
            }
            .ss-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            }
            .ss-pipe-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            }
        }

        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"],
            .main .block-container {
                padding-top: 3.25rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .ss-divider-v {
                display: none;
            }
            .ss-subtitle {
                width: 100%;
            }
            .ss-pipe-grid,
            .ss-nav-grid {
                grid-template-columns: 1fr !important;
            }
            .ss-sec-hdr-top,
            .ss-banner,
            .ss-prompt-bar {
                flex-direction: column;
                align-items: flex-start;
                gap: 6px;
            }
            [data-testid="stTabs"] [data-baseweb="tab-list"] {
                gap: 1.05rem !important;
                overflow-x: auto !important;
                overflow-y: hidden !important;
                flex-wrap: nowrap !important;
                scrollbar-width: thin;
                -webkit-overflow-scrolling: touch;
            }
            [data-testid="stTabs"] button[data-baseweb="tab"] {
                white-space: nowrap !important;
                flex-shrink: 0 !important;
                font-size: 0.80rem !important;
            }
            .ss-kpi-value {
                font-size: 1.38rem;
            }
        }

        @media (max-width: 420px) {
            .ss-kpi-grid {
                grid-template-columns: 1fr !important;
            }
        }
    """
