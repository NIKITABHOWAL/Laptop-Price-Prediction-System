import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from .prediction import predict_price, load_prediction_model

def get_model_evaluation_metrics(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42) -> dict:
    """
    Evaluate the pre-trained Linear Regression model on a held-out test split of the catalog.
    Prevents reporting training error as generalization performance.
    """
    if len(df) < 10:
        return {"error": "Dataset too small for train/test split evaluation"}

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    
    y_test = test_df['Price'].values
    y_pred = predict_price(test_df)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    return {
        "r2_score": float(np.round(r2, 4)),
        "mae": float(np.round(mae, 2)),
        "mse": float(np.round(mse, 2)),
        "rmse": float(np.round(rmse, 2)),
        "test_sample_count": len(test_df),
        "total_sample_count": len(df),
        "split_ratio": f"{int((1-test_size)*100)}% Train / {int(test_size*100)}% Test"
    }

def create_brand_price_chart(df: pd.DataFrame):
    """
    1. Brand-wise average price comparison (Actual vs Predicted).
    """
    preds = predict_price(df)
    temp = df.copy()
    temp['Predicted_Price'] = preds

    brand_stats = temp.groupby('Company').agg(
        Avg_Actual=('Price', 'mean'),
        Avg_Predicted=('Predicted_Price', 'mean')
    ).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=brand_stats['Company'],
        y=brand_stats['Avg_Actual'],
        name='Actual Market Price (Avg)',
        marker_color='#1f77b4'
    ))
    fig.add_trace(go.Bar(
        x=brand_stats['Company'],
        y=brand_stats['Avg_Predicted'],
        name='ML Predicted Price (Avg)',
        marker_color='#ff7f0e'
    ))
    fig.update_layout(
        title="<b>Brand-wise Average Price Comparison (Actual vs Predicted)</b>",
        xaxis_title="Laptop Manufacturer",
        yaxis_title="Average Price (₹)",
        barmode='group',
        template='plotly_white',
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def create_ram_price_chart(df: pd.DataFrame):
    """
    2. RAM-wise price analysis.
    """
    fig = px.box(
        df,
        x='RAM',
        y='Price',
        color='RAM',
        points="all",
        title="<b>RAM-wise Market Price Analysis & Distribution</b>",
        labels={'RAM': 'Installed RAM (GB)', 'Price': 'Market Price (₹)'},
        template='plotly_white'
    )
    fig.update_layout(showlegend=False)
    return fig

def create_processor_price_chart(df: pd.DataFrame):
    """
    3. Processor-wise price comparison.
    """
    proc_order = ['i3', 'AMD RYZEN 5', 'i5', 'i7', 'AMD RYZEN 9', 'i9']
    existing_procs = [p for p in proc_order if p in df['Processor'].unique()]

    fig = px.bar(
        df.groupby('Processor')['Price'].mean().reindex(existing_procs).reset_index(),
        x='Processor',
        y='Price',
        color='Price',
        color_continuous_scale='Viridis',
        title="<b>Processor-wise Average Market Price</b>",
        labels={'Processor': 'Processor Family', 'Price': 'Average Price (₹)'},
        template='plotly_white'
    )
    return fig

def create_price_distribution_chart(df: pd.DataFrame):
    """
    4. Laptop price distribution.
    """
    fig = px.histogram(
        df,
        x='Price',
        nbins=20,
        marginal="box",
        title="<b>Catalog Laptop Price Distribution (₹)</b>",
        labels={'Price': 'Laptop Price (₹)'},
        color_discrete_sequence=['#2ca02c'],
        template='plotly_white'
    )
    return fig

def create_gpu_price_chart(df: pd.DataFrame):
    """
    5. GPU-wise price analysis.
    """
    fig = px.box(
        df,
        x='GPU',
        y='Price',
        color='GPU',
        points="all",
        title="<b>GPU-wise Price Comparison Across Graphics Tiers</b>",
        labels={'GPU': 'Graphics Class', 'Price': 'Market Price (₹)'},
        template='plotly_white'
    )
    fig.update_layout(showlegend=False)
    return fig

def create_actual_vs_predicted_chart(df: pd.DataFrame):
    """
    6. Actual vs Predicted Price comparison with identity line (y = x).
    """
    preds = predict_price(df)
    temp = df.copy()
    temp['Predicted_Price'] = preds
    temp['Residual'] = temp['Price'] - temp['Predicted_Price']

    fig = go.Figure()
    
    # Scatter points
    fig.add_trace(go.Scatter(
        x=temp['Price'],
        y=temp['Predicted_Price'],
        mode='markers',
        text=[f"{r['Model_Name']} (₹{r['Price']:,.0f})" for _, r in temp.iterrows()],
        marker=dict(
            size=9,
            color=np.abs(temp['Residual']),
            colorscale='Blues',
            showscale=True,
            colorbar=dict(title="Absolute Error (₹)")
        ),
        name="Laptops"
    ))

    # Perfect prediction identity line
    min_val = min(temp['Price'].min(), temp['Predicted_Price'].min()) * 0.9
    max_val = max(temp['Price'].max(), temp['Predicted_Price'].max()) * 1.1
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        line=dict(color='red', dash='dash', width=2),
        name='Ideal Parity (y = x)'
    ))

    fig.update_layout(
        title="<b>Actual Market Price vs. ML Linear Regression Predicted Price</b>",
        xaxis_title="Actual Market Price (₹)",
        yaxis_title="ML Predicted Price (₹)",
        template='plotly_white',
        hovermode='closest'
    )
    return fig

