import dash
from dash import dcc, html
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from attribution import (
    first_touch, last_touch,
    linear, time_decay, markov_chain, df
)
from preprocessing import get_converted_users


print("Running models...")
ft  = first_touch()
lt  = last_touch()
lin = linear()
td  = time_decay()
mk  = markov_chain()
print("All models complete.")


all_ch = sorted(set(
    list(ft.index) + list(lt.index) +
    list(lin.index) + list(td.index)
))

combined = pd.DataFrame({
    'Channel':      all_ch,
    'First Touch':  [round(float(ft.get(c, 0)), 2)  for c in all_ch],
    'Last Touch':   [round(float(lt.get(c, 0)), 2)  for c in all_ch],
    'Linear':       [round(float(lin.get(c, 0)), 2) for c in all_ch],
    'Time Decay':   [round(float(td.get(c, 0)), 2)  for c in all_ch],
    'Markov Chain': [round(float(mk.get(c, 0)), 3)  for c in all_ch],
})


total_users     = df['user_id'].nunique()
converted_count = len(get_converted_users(df))
conversion_rate = round(converted_count / total_users * 100, 1)
total_spend     = round(df['cost_usd'].sum(), 2)

COLORS = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']




app = dash.Dash(__name__)
app.title = "TEYZIX CORE Attribution Dashboard"

CARD_STYLE = {
    'flex': '1',
    'backgroundColor': 'white',
    'borderRadius': '10px',
    'padding': '20px',
    'textAlign': 'center',
    'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'
}

SECTION_STYLE = {
    'backgroundColor': 'white',
    'borderRadius': '10px',
    'padding': '25px',
    'marginBottom': '25px',
    'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'
}

app.layout = html.Div(
    style={
        'fontFamily': 'Segoe UI, Arial, sans-serif',
        'backgroundColor': '#f0f2f5',
        'padding': '30px',
        'minHeight': '100vh'
    },
    children=[

       
        html.Div(style={
            'background': 'linear-gradient(135deg, #1a1a2e, #16213e)',
            'borderRadius': '12px',
            'padding': '30px',
            'marginBottom': '25px',
            'textAlign': 'center'
        }, children=[
            html.H1(
                " Multi-Touch Attribution Dashboard",
                style={'color': 'white', 'margin': '0', 'fontSize': '28px'}
            ),
            html.P(
                "TEYZIX CORE Internship — Marketing Channel Analysis Dashboard | Designed, Developed & Analyzed by Muhammad Irfan | Data Analyst",
                style={'color': '#aaaaaa', 'marginTop': '8px', 'marginBottom': '0'}
            ),
        ]),

        
        html.Div(
            style={'display': 'flex', 'gap': '15px', 'marginBottom': '25px'},
            children=[
                html.Div(style=CARD_STYLE, children=[
                    html.H2(str(total_users),
                            style={'color': '#3498db', 'margin': '0', 'fontSize': '36px'}),
                    html.P("Total Users", style={'color': 'gray', 'margin': '5px 0 0 0'})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H2(str(converted_count),
                            style={'color': '#2ecc71', 'margin': '0', 'fontSize': '36px'}),
                    html.P("Conversions", style={'color': 'gray', 'margin': '5px 0 0 0'})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H2(f"{conversion_rate}%",
                            style={'color': '#e74c3c', 'margin': '0', 'fontSize': '36px'}),
                    html.P("Conversion Rate", style={'color': 'gray', 'margin': '5px 0 0 0'})
                ]),
                html.Div(style=CARD_STYLE, children=[
                    html.H2(f"${total_spend:,.2f}",
                            style={'color': '#f39c12', 'margin': '0', 'fontSize': '36px'}),
                    html.P("Total Ad Spend", style={'color': 'gray', 'margin': '5px 0 0 0'})
                ]),
            ]
        ),

        
        html.Div(style=SECTION_STYLE, children=[
            html.H3(" Attribution Model Comparison",
                    style={'marginTop': '0', 'color': '#2c3e50'}),
            dcc.Graph(
                figure=go.Figure([
                    go.Bar(name='First Touch',  x=combined['Channel'],
                           y=combined['First Touch'],  marker_color=COLORS[0]),
                    go.Bar(name='Last Touch',   x=combined['Channel'],
                           y=combined['Last Touch'],   marker_color=COLORS[1]),
                    go.Bar(name='Linear',       x=combined['Channel'],
                           y=combined['Linear'],       marker_color=COLORS[2]),
                    go.Bar(name='Time Decay',   x=combined['Channel'],
                           y=combined['Time Decay'],   marker_color=COLORS[3]),
                    go.Bar(name='Markov Chain', x=combined['Channel'],
                           y=combined['Markov Chain'], marker_color=COLORS[4]),
                ]).update_layout(
                    barmode='group',
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    title='Credit Score Given to Each Channel by Each Model',
                    legend=dict(orientation='h', y=-0.25),
                    margin=dict(t=50, b=100),
                    yaxis_title='Attribution Credit',
                    xaxis_title='Marketing Channel'
                )
            )
        ]),

        
        html.Div(style=SECTION_STYLE, children=[
            html.H3(" Credit Distribution Per Model",
                    style={'marginTop': '0', 'color': '#2c3e50'}),
            html.Div(
                style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '15px'},
                children=[
                    dcc.Graph(
                        figure=px.pie(
                            combined, values='First Touch', names='Channel',
                            title='First Touch',
                            color_discrete_sequence=px.colors.qualitative.Set2
                        ),
                        style={'width': '31%', 'minWidth': '250px'}
                    ),
                    dcc.Graph(
                        figure=px.pie(
                            combined, values='Last Touch', names='Channel',
                            title='Last Touch',
                            color_discrete_sequence=px.colors.qualitative.Set2
                        ),
                        style={'width': '31%', 'minWidth': '250px'}
                    ),
                    dcc.Graph(
                        figure=px.pie(
                            combined, values='Linear', names='Channel',
                            title='Linear',
                            color_discrete_sequence=px.colors.qualitative.Set2
                        ),
                        style={'width': '31%', 'minWidth': '250px'}
                    ),
                    dcc.Graph(
                        figure=px.pie(
                            combined, values='Time Decay', names='Channel',
                            title='Time Decay',
                            color_discrete_sequence=px.colors.qualitative.Set2
                        ),
                        style={'width': '31%', 'minWidth': '250px'}
                    ),
                    dcc.Graph(
                        figure=px.pie(
                            combined, values='Markov Chain', names='Channel',
                            title='Markov Chain (Bonus)',
                            color_discrete_sequence=px.colors.qualitative.Set2
                        ),
                        style={'width': '31%', 'minWidth': '250px'}
                    ),
                ]
            )
        ]),

       
        html.Div(style=SECTION_STYLE, children=[
            html.H3(" Total Touchpoints Per Channel",
                    style={'marginTop': '0', 'color': '#2c3e50'}),
            dcc.Graph(
                figure=px.bar(
                    df['channel'].value_counts().reset_index(),
                    x='channel',
                    y='count',
                    color='channel',
                    title='How Many Times Each Channel Appeared in All Journeys',
                    color_discrete_sequence=px.colors.qualitative.Set2
                ).update_layout(
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    showlegend=False,
                    xaxis_title='Channel',
                    yaxis_title='Number of Touchpoints'
                )
            )
        ]),

        
        html.Div(style=SECTION_STYLE, children=[
            html.H3(" Ad Spend by Channel",
                    style={'marginTop': '0', 'color': '#2c3e50'}),
            dcc.Graph(
                figure=px.bar(
                    df.groupby('channel')['cost_usd'].sum().reset_index(),
                    x='channel',
                    y='cost_usd',
                    color='channel',
                    title='Total Money Spent Per Marketing Channel',
                    color_discrete_sequence=px.colors.qualitative.Pastel
                ).update_layout(
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    showlegend=False,
                    xaxis_title='Channel',
                    yaxis_title='Total Spend (USD)'
                )
            )
        ]),

       
        html.Div(style=SECTION_STYLE, children=[
            html.H3(" Attribution Scores — All Models",
                    style={'marginTop': '0', 'color': '#2c3e50'}),
            html.Table(
                style={'width': '100%', 'borderCollapse': 'collapse', 'fontSize': '14px'},
                children=[
                    html.Thead(
                        html.Tr([
                            html.Th(col, style={
                                'backgroundColor': '#1a1a2e',
                                'color': 'white',
                                'padding': '12px 16px',
                                'textAlign': 'center',
                                'fontWeight': 'bold'
                            }) for col in combined.columns
                        ])
                    ),
                    html.Tbody([
                        html.Tr([
                            html.Td(
                                combined.iloc[i][col],
                                style={
                                    'padding': '10px 16px',
                                    'textAlign': 'center',
                                    'borderBottom': '1px solid #eee',
                                    'backgroundColor': '#f8f9fa' if i % 2 == 0 else 'white'
                                }
                            ) for col in combined.columns
                        ]) for i in range(len(combined))
                    ])
                ]
            )
        ]),

        
        html.P(
            "Dataset: Synthetically generated for TEYZIX CORE Task DA-2 | Dashboard Designed & Developed by Muhammad Irfan (Data Analyst) |Built using Python, Pandas, Plotly Dash",
            style={
                'textAlign': 'center',
                'color': '#aaaaaa',
                'marginTop': '20px',
                'fontSize': '13px'
            }
        ),
    ]
)

if __name__ == '__main__':
    app.run(debug=True)
