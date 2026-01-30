import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.preprocessing import LabelEncoder
import json

# Configuration
INPUT_FILE = 'student_lifestyle_100k.csv'
OUTPUT_FILE = 'student_depression_report.html'

def generate_report():
    print(f"Loading data from {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE, encoding='ascii')
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Handle column names
    gpa_col = 'CGPA' if 'CGPA' in df.columns else 'GPA'
    sleep_col = 'Sleep_Duration' if 'Sleep_Duration' in df.columns else 'Sleep_Hours'
    
    # Calculate Metrics
    total_students = len(df)
    depression_rate = (df['Depression'].sum() / total_students) * 100
    avg_gpa = df[gpa_col].mean()

    # --- ML Training for JS Export ---
    print("Training ML model for JS export...")
    model_df = df.copy().dropna()
    le_dict = {}
    categorical_cols = model_df.select_dtypes(include=['object']).columns.tolist()
    for col in categorical_cols:
        le = LabelEncoder()
        model_df[col] = le.fit_transform(model_df[col])
        le_dict[col] = {label: int(code) for label, code in zip(le.classes_, le.transform(le.classes_))}
    
    X = model_df.drop(['Depression', 'Student_ID'] if 'Student_ID' in model_df.columns else ['Depression'], axis=1)
    y = model_df['Depression']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, model.predict(X_test))
    
    js_model_data = {
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "features": X.columns.tolist(),
        "encoders": le_dict
    }

    # --- Visualizations ---
    print("Generating visualizations...")
    plotly_template = "plotly_white"
    
    # 1. Feature Correlation
    corr = model_df.corr()['Depression'].drop('Depression').sort_values(ascending=False)
    if 'Student_ID' in corr: corr = corr.drop('Student_ID')
    fig_corr = px.bar(corr, x=corr.index, y=corr.values, title='Impact Factors on Depression', 
                      color=corr.values, color_continuous_scale='RdBu_r', template=plotly_template)
    fig_corr.update_layout(title_font_family="Outfit", font_family="Inter")
    corr_html = fig_corr.to_html(full_html=False, include_plotlyjs='cdn')

    # 2. Sleep vs GPA
    sample_df = df.sample(min(3000, len(df)))
    fig_scatter = px.scatter(sample_df, x=sleep_col, y=gpa_col, color='Depression', 
                             title='Sleep Duration vs Academic Performance',
                             color_discrete_map={0: '#34d399', 1: '#f87171'}, opacity=0.6, template=plotly_template)
    fig_scatter.update_layout(title_font_family="Outfit", font_family="Inter")
    scatter_html = fig_scatter.to_html(full_html=False, include_plotlyjs=False)

    # 3. Departmental Distribution
    dept_counts = df.groupby(['Department', 'Depression']).size().reset_index(name='Count')
    fig_dept = px.bar(dept_counts, x='Department', y='Count', color='Depression', barmode='group',
                      title='Student Distribution by Department',
                      color_discrete_map={0: '#6366f1', 1: '#f43f5e'}, template=plotly_template)
    fig_dept.update_layout(title_font_family="Outfit", font_family="Inter")
    dept_html = fig_dept.to_html(full_html=False, include_plotlyjs=False)

    # 4. Stress Levels
    fig_stress = px.histogram(df, x='Stress_Level', color='Depression', barmode='group',
                             title='Stress Intensity vs Clinical Depression',
                             color_discrete_map={0: '#60a5fa', 1: '#fb7185'}, template=plotly_template)
    fig_stress.update_layout(title_font_family="Outfit", font_family="Inter")
    stress_html = fig_stress.to_html(full_html=False, include_plotlyjs=False)

    # 5. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, fill='tozeroy', name=f'AUC = {auc(fpr, tpr):.2f}', line=dict(color='#6366f1', width=3)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color='#94a3b8', dash='dash')))
    fig_roc.update_layout(title='Model Evaluation (ROC)', xaxis_title='FPR', yaxis_title='TPR', template=plotly_template, title_font_family="Outfit")
    roc_html = fig_roc.to_html(full_html=False, include_plotlyjs=False)

    # --- Assemble Personalized HTML ---
    print("Assembling personalized report for Louey Barbirou...")
    
    form_inputs_html = ""
    for feat in X.columns:
        if feat in le_dict:
            options = "".join([f'<option value="{label}">{label}</option>' for label in le_dict[feat].keys()])
            form_inputs_html += f"""
                <div class="mb-4">
                    <label class="block text-[10px] uppercase font-bold text-indigo-400 mb-1 tracking-widest">{feat}</label>
                    <select id="feat_{feat}" class="w-full bg-slate-900/50 border border-slate-700 rounded-lg px-4 py-2 text-sm text-white focus:border-indigo-500 outline-none transition-all">
                        {options}
                    </select>
                </div>
            """
        else:
            avg_val = df[feat].mean() if feat in df else 0
            form_inputs_html += f"""
                <div class="mb-4">
                    <label class="block text-[10px] uppercase font-bold text-indigo-400 mb-1 tracking-widest">{feat}</label>
                    <input type="number" id="feat_{feat}" step="0.1" value="{avg_val:.1f}" class="w-full bg-slate-900/50 border border-slate-700 rounded-lg px-4 py-2 text-sm text-white focus:border-indigo-500 outline-none transition-all">
                </div>
            """

    html_template = f"""
    <!DOCTYPE html>
    <html lang="en" class="scroll-smooth">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Student Health Analysis | Louey Barbirou</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;700;800&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
        <style>
            body {{ font-family: 'Inter', sans-serif; background: #0f172a; color: #f1f5f9; }}
            h1, h2, h3 {{ font-family: 'Outfit', sans-serif; }}
            .vibrant-card {{ background: rgba(30, 41, 59, 0.7); backdrop-filter: blur(12px); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 20px; box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1); }}
            .gradient-text {{ background: linear-gradient(135deg, #818cf8 0%, #c084fc 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
            .nav-active {{ position: relative; color: #818cf8 !important; }}
            .nav-active::after {{ content: ''; position: absolute; bottom: -4px; left: 0; width: 100%; height: 2px; background: #818cf8; }}
            .hidden {{ display: none; }}
            .chart-container {{ background: white; border-radius: 16px; overflow: hidden; }}
        </style>
    </head>
    <body class="antialiased min-h-screen">
        <div class="max-w-7xl mx-auto px-6 py-12">
            <!-- Navigation -->
            <nav class="flex flex-col md:flex-row justify-between items-center mb-16 gap-6">
                <div class="flex items-center space-x-4">
                    <div class="w-12 h-12 bg-indigo-600 rounded-2xl flex items-center justify-center text-white font-black text-2xl shadow-lg shadow-indigo-500/30">LB</div>
                    <span class="text-2xl font-bold tracking-tight text-white">Student<span class="text-indigo-500">Analysis</span></span>
                </div>
                <div class="flex space-x-10 text-sm font-semibold uppercase tracking-widest text-slate-400">
                    <button onclick="showTab('tab-insights')" id="idx-insights" class="nav-active transition-colors hover:text-white">Dashboard</button>
                    <button onclick="showTab('tab-predict')" id="idx-predict" class="transition-colors hover:text-white">Predictor</button>
                    <button onclick="showTab('tab-report')" id="idx-report" class="transition-colors hover:text-white">Summary</button>
                </div>
            </nav>

            <!-- Hero Panel -->
            <section class="mb-16 grid grid-cols-1 lg:grid-cols-4 gap-8">
                <div class="lg:col-span-3 vibrant-card p-10 flex flex-col justify-center">
                    <span class="inline-block px-3 py-1 mb-6 text-[10px] font-bold uppercase tracking-[0.2em] bg-indigo-500/10 text-indigo-400 rounded-lg">Personal Project by Louey Barbirou</span>
                    <h1 class="text-5xl md:text-6xl font-black text-white leading-tight mb-6">Student <span class="gradient-text">Mental Health</span> Analysis.</h1>
                    <p class="text-lg text-slate-400 max-w-2xl">Exploring how lifestyle choices impact student well-being through data-driven insights and machine learning.</p>
                </div>
                <div class="vibrant-card p-10 border-indigo-500/20 bg-indigo-600/5 flex flex-col justify-center items-center text-center">
                    <p class="text-sm font-bold text-indigo-400 uppercase tracking-widest mb-2">Model Accuracy</p>
                    <p class="text-6xl font-black text-white">{accuracy:.2%}</p>
                </div>
            </section>

            <!-- Stats Bar -->
            <div class="grid grid-cols-2 md:grid-cols-4 gap-6 mb-16 text-center">
                <div class="vibrant-card p-6">
                    <p class="text-xs font-bold text-slate-500 uppercase tracking-widest mb-1">Total Dataset</p>
                    <p class="text-2xl font-bold text-white">{total_students:,}</p>
                </div>
                <div class="vibrant-card p-6 border-red-500/20">
                    <p class="text-xs font-bold text-slate-500 uppercase tracking-widest mb-1">Depression Rate</p>
                    <p class="text-2xl font-bold text-red-400">{depression_rate:.1f}%</p>
                </div>
                <div class="vibrant-card p-6 border-green-500/20">
                    <p class="text-xs font-bold text-slate-500 uppercase tracking-widest mb-1">Mean GPA</p>
                    <p class="text-2xl font-bold text-green-400">{avg_gpa:.2f}</p>
                </div>
                <div class="vibrant-card p-6">
                    <p class="text-xs font-bold text-slate-500 uppercase tracking-widest mb-1">Features</p>
                    <p class="text-2xl font-bold text-white">{len(X.columns)} Factors</p>
                </div>
            </div>

            <!-- Dashboard Components -->
            <div id="tab-insights" class="space-y-12">
                <div class="grid grid-cols-1 lg:grid-cols-2 gap-12">
                    <div class="vibrant-card p-1">
                        <div class="chart-container">{corr_html}</div>
                    </div>
                    <div class="vibrant-card p-1">
                        <div class="chart-container">{scatter_html}</div>
                    </div>
                </div>
                <div class="vibrant-card p-1">
                    <div class="chart-container">{dept_html}</div>
                </div>
                <div class="grid grid-cols-1 lg:grid-cols-2 gap-12">
                    <div class="vibrant-card p-1">
                        <div class="chart-container">{stress_html}</div>
                    </div>
                    <div class="vibrant-card p-1">
                        <div class="chart-container">{roc_html}</div>
                    </div>
                </div>
            </div>

            <!-- Simulator Component -->
            <div id="tab-predict" class="hidden">
                <div class="grid grid-cols-1 lg:grid-cols-3 gap-12 items-start">
                    <div class="vibrant-card p-10 lg:col-span-1 border-t-4 border-indigo-500">
                        <h3 class="text-2xl font-bold mb-8">Predict Now</h3>
                        <div class="space-y-2">
                            {form_inputs_html}
                            <button onclick="runPrediction()" class="w-full mt-6 bg-gradient-to-r from-indigo-600 to-violet-600 text-white font-black uppercase tracking-widest py-4 rounded-xl shadow-lg shadow-indigo-600/20 hover:scale-[1.02] active:scale-95 transition-all">
                                Predict Status
                            </button>
                        </div>
                    </div>
                    <div class="lg:col-span-2 vibrant-card p-12 flex flex-col justify-center items-center text-center min-h-[500px]">
                        <div id="res-wait" class="space-y-6">
                            <h4 class="text-2xl font-bold text-slate-500">Ready for Simulation</h4>
                        </div>
                        <div id="res-done" class="hidden w-full max-w-md space-y-12">
                            <div>
                                <h3 id="res-text" class="text-5xl font-black text-white">READY</h3>
                            </div>
                            <div class="space-y-6">
                                <div class="w-full bg-slate-800 h-4 rounded-full overflow-hidden p-1">
                                    <div id="res-bar" class="h-full rounded-full transition-all duration-1000" style="width: 0%"></div>
                                </div>
                                <p id="res-prob" class="text-2xl font-bold text-indigo-400">Confidence: 0%</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Report Component -->
            <div id="tab-report" class="hidden">
                <div class="vibrant-card p-12 max-w-4xl mx-auto space-y-10">
                    <h2 class="text-4xl font-black gradient-text">Project Summary</h2>
                    <div class="space-y-6 text-slate-400 text-lg leading-relaxed">
                        <p>This project uses a dataset of 100,000 students to identify key lifestyle factors linked to depression. Using Logistic Regression, I achieved a high accuracy in predicting mental health risk patterns.</p>
                        <p>Main findings show a strong correlation between sleep duration, stress levels, and academic pressure. This analysis can help in understanding student well-being better.</p>
                    </div>
                </div>
            </div>

            <!-- Footer -->
            <footer class="mt-32 pt-12 border-t border-slate-800 text-center text-slate-500 text-sm">
                <p>&copy; 2026 Louey Barbirou | Student Depression Analysis Portfolio</p>
            </footer>
        </div>

        <script>
            const model = {json.dumps(js_model_data)};

            function showTab(id) {{
                ['tab-insights', 'tab-predict', 'tab-report'].forEach(tid => document.getElementById(tid).classList.add('hidden'));
                document.getElementById(id).classList.remove('hidden');
                
                ['idx-insights', 'idx-predict', 'idx-report'].forEach(bid => document.getElementById(bid).classList.remove('nav-active'));
                document.getElementById('idx-' + id.replace('tab-', '')).classList.add('nav-active');
                window.scrollTo(0,0);
            }}

            function runPrediction() {{
                document.getElementById('res-wait').classList.add('hidden');
                document.getElementById('res-done').classList.remove('hidden');
                
                let z = model.intercept;
                model.features.forEach((f, i) => {{
                    const el = document.getElementById('feat_' + f);
                    let val = f in model.encoders ? model.encoders[f][el.value] : parseFloat(el.value) || 0;
                    z += model.coefficients[i] * val;
                }});

                const prob = 1 / (1 + Math.exp(-z));
                const risk = prob > 0.5;

                const t = document.getElementById('res-text');
                const b = document.getElementById('res-bar');
                const p = document.getElementById('res-prob');

                t.innerText = risk ? 'Risk Identified' : 'No Risk Detected';
                t.className = 'text-5xl font-black ' + (risk ? 'text-rose-500' : 'text-emerald-500');
                
                b.style.width = (prob * 100) + '%';
                b.className = 'h-full rounded-full transition-all duration-1000 ' + (risk ? 'bg-rose-500' : 'bg-emerald-500');
                p.innerText = 'Confidence: ' + (prob * 100).toFixed(1) + '%';
            }}
        </script>
    </body>
    </html>
    """

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write(html_template)
    
    print(f"Personalized Portfolio generated for Louey Barbirou: {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_report()
