
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="CampusIQ | Student Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5eaf5;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0e1628;
    border-right: 1px solid #202c42;
}

[data-testid="stSidebar"] * {
    color: #dbe5f5;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #9aaac4;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f1f5ff !important;
    letter-spacing: -0.5px;
}

p, label, span {
    color: #c5d0e2;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #151f33, #111a2b);
    border: 1px solid #25334b;
    padding: 20px;
    border-radius: 16px;
}

[data-testid="stMetricLabel"] {
    color: #93a4bf !important;
}

[data-testid="stMetricValue"] {
    color: #f4f7ff !important;
}

[data-testid="stMetricDelta"] {
    color: #66d9b0 !important;
}

div[data-testid="stForm"] {
    background: #111a2b;
    padding: 22px;
    border: 1px solid #26354e;
    border-radius: 18px;
}

div[data-testid="stForm"] label {
    color: #d7e1f1 !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #4f75f2, #7665e9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.4rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border: 1px solid #9db5ff;
    transform: translateY(-1px);
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #172238;
    border-radius: 10px;
    border-color: #2b3b56;
}

div[data-testid="stSlider"] [data-baseweb="slider"] {
    padding-top: 8px;
}

hr {
    border-color: #243149;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.ciq-brand {
    padding: 8px 0 22px 0;
}

.ciq-logo {
    font-size: 30px;
    font-weight: 800;
    color: #f5f7ff;
    letter-spacing: -1px;
}

.ciq-logo span {
    color: #7295ff;
}

.ciq-tagline {
    font-size: 12px;
    color: #8293ae;
    margin-top: 4px;
}

.ciq-banner {
    background: linear-gradient(120deg, #172846, #242651, #17263c);
    padding: 28px 30px;
    border-radius: 20px;
    border: 1px solid #304264;
    margin-bottom: 22px;
}

.ciq-banner h2 {
    margin: 0;
    font-size: 27px;
}

.ciq-banner p {
    margin: 8px 0 0 0;
    color: #aebfda;
}

.ciq-card {
    background: linear-gradient(145deg, #151f33, #111a2b);
    border: 1px solid #26354c;
    border-radius: 17px;
    padding: 21px;
    min-height: 155px;
}

.ciq-card-title {
    font-size: 13px;
    color: #96a8c4;
    font-weight: 600;
}

.ciq-card-value {
    font-size: 29px;
    font-weight: 800;
    color: #f4f7ff;
    margin-top: 12px;
}

.ciq-card-sub {
    color: #8295b4;
    font-size: 12px;
    margin-top: 8px;
}

.ciq-section {
    font-size: 19px;
    font-weight: 700;
    color: #eef3ff;
    margin: 10px 0 14px 0;
}

.ciq-pill {
    display: inline-block;
    background: #1e2c47;
    color: #91b0ff;
    border: 1px solid #33496d;
    padding: 5px 11px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 600;
}

.ciq-footer {
    color: #61728e;
    font-size: 12px;
    text-align: center;
    padding: 20px 0;
}

[data-testid="stDataFrame"] {
    border: 1px solid #26354c;
    border-radius: 12px;
}

[data-testid="stPlotlyChart"] {
    background: #111a2b;
    border-radius: 15px;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


@st.cache_resource
def load_models():
    placement_model = joblib.load(
        os.path.join(MODEL_DIR, "placement_model.pkl")
    )

    academic_model = joblib.load(
        os.path.join(MODEL_DIR, "academic_model.pkl")
    )

    career_skills = joblib.load(
        os.path.join(MODEL_DIR, "career_skills.pkl")
    )

    learning_resources = joblib.load(
        os.path.join(MODEL_DIR, "learning_resources.pkl")
    )

    app_config = joblib.load(
        os.path.join(MODEL_DIR, "app_config.pkl")
    )

    return (
        placement_model,
        academic_model,
        career_skills,
        learning_resources,
        app_config
    )


try:
    (
        placement_model,
        academic_model,
        career_skills,
        learning_resources,
        app_config
    ) = load_models()

except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.stop()


all_skills = sorted({
    skill
    for requirements in career_skills.values()
    for skill in requirements
})

career_count = len(career_skills)
skill_count = len(all_skills)


def banner(title, subtitle):
    st.markdown(f"""
    <div class="ciq-banner">
        <h2>{title}</h2>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def card(title, value, subtitle):
    st.markdown(f"""
    <div class="ciq-card">
        <div class="ciq-card-title">{title}</div>
        <div class="ciq-card-value">{value}</div>
        <div class="ciq-card-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="ciq-section">{title}</div>', unsafe_allow_html=True)


def show_prediction(value, title="Prediction Result"):
    st.markdown("---")
    section(title)
    st.success(f"### {value}")


def show_score(value, title="Predicted Score"):
    value = float(value)
    st.markdown("---")
    section(title)
    st.metric("Predicted Final Score", f"{value:.2f}")
    st.progress(min(max(value / 100, 0.0), 1.0))


def make_navigation():
    pages = [
        "Dashboard",
        "Academic Prediction",
        "Placement Prediction",
        "Career Recommendation",
        "Skill Gap Analysis"
    ]

    icons = {
        "Dashboard": "⌂",
        "Academic Prediction": "◈",
        "Placement Prediction": "◎",
        "Career Recommendation": "✧",
        "Skill Gap Analysis": "⌁"
    }

    st.sidebar.markdown("""
    <div class="ciq-brand">
        <div class="ciq-logo">Campus<span>IQ</span></div>
        <div class="ciq-tagline">STUDENT INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("### Navigation")

    selected = st.sidebar.radio(
        "Choose a module",
        pages,
        format_func=lambda p: f"{icons[p]}   {p}",
        label_visibility="collapsed"
    )

    st.sidebar.divider()

    st.sidebar.markdown("### Platform")
    st.sidebar.markdown(
        f"""
        <div style="font-size:13px;color:#8495b0;line-height:2">
        ◉ &nbsp; AI Models Loaded<br>
        ◉ &nbsp; {career_count} Career Paths<br>
        ◉ &nbsp; {skill_count} Skills Indexed
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.divider()
    st.sidebar.caption("CampusIQ • MCA PBL Mini Project")

    return selected


page = make_navigation()


# =========================
# DASHBOARD
# =========================

if page == "Dashboard":

    banner(
        "Student Intelligence Dashboard",
        "An AI-powered workspace for academic insights, career planning and placement readiness."
    )

    st.markdown("### Welcome to CampusIQ 👋")
    st.write(
        "Explore student performance, discover career paths, "
        "and identify the skills needed to prepare for future opportunities."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        card("AI MODULES", "04", "Integrated intelligence modules")

    with col2:
        card("CAREER PATHS", career_count, "Career profiles available")

    with col3:
        card("SKILL CATALOG", skill_count, "Skills tracked by the system")

    with col4:
        card("ML MODELS", "02", "Academic and placement prediction")

    st.markdown("")
    section("Explore CampusIQ")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ciq-card">
            <div class="ciq-card-title">◈ &nbsp; ACADEMIC INTELLIGENCE</div>
            <h3>Academic Performance</h3>
            <p>Estimate final scores using attendance, midterm performance,
            assignments, quizzes, participation and projects.</p>
            <div class="ciq-pill">Regression Model</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="ciq-card">
            <div class="ciq-card-title">✧ &nbsp; CAREER DISCOVERY</div>
            <h3>Career Recommendation</h3>
            <p>Compare your current skills with different career profiles
            and explore the career paths that best match your strengths.</p>
            <div class="ciq-pill">Skill Matching</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="ciq-card">
            <div class="ciq-card-title">◎ &nbsp; PLACEMENT INTELLIGENCE</div>
            <h3>Placement Prediction</h3>
            <p>Analyze student profiles and estimate placement outcomes
            based on academic, technical and soft-skill attributes.</p>
            <div class="ciq-pill">Classification Model</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="ciq-card">
            <div class="ciq-card-title">⌁ &nbsp; SKILL DEVELOPMENT</div>
            <h3>Skill Gap Analysis</h3>
            <p>Identify the difference between your current abilities
            and career requirements, with learning suggestions.</p>
            <div class="ciq-pill">Personalized Insights</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    section("Career paths available")

    careers = list(career_skills.keys())

    career_cols = st.columns(3)

    for index, career in enumerate(careers):
        with career_cols[index % 3]:
            skills = career_skills[career]
            st.markdown(f"""
            <div class="ciq-card" style="min-height:115px;margin-bottom:12px">
                <div class="ciq-card-title">CAREER PROFILE</div>
                <div style="font-size:18px;font-weight:700;margin-top:12px;color:#edf3ff">
                    {career}
                </div>
                <div class="ciq-card-sub">{len(skills)} required skills</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")
    st.info("Select a module from the sidebar to begin your analysis.")


# =========================
# ACADEMIC PREDICTION
# =========================

elif page == "Academic Prediction":

    banner(
        "Academic Performance Analyzer",
        "Estimate a student's final academic score from academic indicators."
    )

    with st.form("academic_form"):

        section("Student academic information")

        col1, col2 = st.columns(2)

        with col1:
            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            midterm = st.number_input(
                "Midterm Score",
                min_value=0.0,
                value=60.0
            )

            assignments = st.number_input(
                "Assignments Average",
                min_value=0.0,
                value=70.0
            )

        with col2:
            quizzes = st.number_input(
                "Quizzes Average",
                min_value=0.0,
                value=70.0
            )

            participation = st.number_input(
                "Participation Score",
                min_value=0.0,
                value=70.0
            )

            projects = st.number_input(
                "Projects Score",
                min_value=0.0,
                value=70.0
            )

        submitted = st.form_submit_button(
            "✦ Predict Academic Score",
            use_container_width=True
        )

    if submitted:

        academic_input = pd.DataFrame([{
            "Attendance (%)": attendance,
            "Midterm_Score": midterm,
            "Assignments_Avg": assignments,
            "Quizzes_Avg": quizzes,
            "Participation_Score": participation,
            "Projects_Score": projects
        }])

        prediction = academic_model.predict(academic_input)[0]

        show_score(prediction)

        st.caption(
            "The predicted score is an estimate generated by the trained model, "
            "not a guaranteed examination result."
        )


# =========================
# PLACEMENT PREDICTION
# =========================

elif page == "Placement Prediction":

    banner(
        "Placement Readiness Predictor",
        "Analyze student attributes and estimate the placement outcome."
    )

    with st.form("placement_form"):

        section("Personal & academic profile")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=15,
                max_value=60,
                value=22
            )

            gender = st.selectbox(
                "Gender",
                app_config["gender"]
            )

            degree = st.selectbox(
                "Degree",
                app_config["degree"]
            )

            branch = st.selectbox(
                "Branch",
                app_config["branch"]
            )

            cgpa = st.number_input(
                "CGPA",
                min_value=0.0,
                max_value=10.0,
                value=7.0
            )

            internships = st.number_input(
                "Internships",
                min_value=0,
                max_value=20,
                value=1
            )

            projects = st.number_input(
                "Projects Completed",
                min_value=0,
                max_value=50,
                value=3
            )

        with col2:
            coding = st.number_input(
                "Coding Skills (dataset scale)",
                min_value=0,
                max_value=10,
                value=5
            )

            communication = st.number_input(
                "Communication Skills (dataset scale)",
                min_value=0,
                max_value=10,
                value=6
            )

            aptitude = st.number_input(
                "Aptitude Test Score",
                min_value=0,
                max_value=100,
                value=65
            )

            soft_skills = st.number_input(
                "Soft Skills Rating (dataset scale)",
                min_value=0,
                max_value=10,
                value=6
            )

            certifications = st.number_input(
                "Certifications",
                min_value=0,
                max_value=50,
                value=1
            )

            backlogs = st.number_input(
                "Backlogs",
                min_value=0,
                max_value=20,
                value=0
            )

        submitted = st.form_submit_button(
            "✦ Predict Placement",
            use_container_width=True
        )

    if submitted:

        placement_input = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Degree": degree,
            "Branch": branch,
            "CGPA": cgpa,
            "Internships": internships,
            "Projects": projects,
            "Coding_Skills": coding,
            "Communication_Skills": communication,
            "Aptitude_Test_Score": aptitude,
            "Soft_Skills_Rating": soft_skills,
            "Certifications": certifications,
            "Backlogs": backlogs
        }])

        prediction = placement_model.predict(placement_input)[0]

        show_prediction(prediction, "Placement Prediction Result")

        if hasattr(placement_model, "predict_proba"):
            try:
                probabilities = placement_model.predict_proba(placement_input)[0]
                confidence = max(probabilities) * 100

                st.metric("Model Confidence", f"{confidence:.1f}%")
                st.progress(float(max(0, min(confidence, 100))) / 100)

            except Exception:
                pass

        st.caption(
            "This result is a model estimate and does not guarantee employment."
        )


# =========================
# CAREER RECOMMENDATION
# =========================

elif page == "Career Recommendation":

    banner(
        "Career Discovery Engine",
        "Discover career profiles that align with your current skill strengths."
    )

    st.write(
        "Rate your skills from 1 (Beginner) to 5 (Expert). "
        "The system compares your ratings with career requirements."
    )

    with st.form("career_form"):

        section("Your skill profile")

        student_skills = {}

        for index, skill in enumerate(all_skills):

            if index % 2 == 0:
                col1, col2 = st.columns(2)

            with col1 if index % 2 == 0 else col2:
                student_skills[skill] = st.slider(
                    skill,
                    min_value=1,
                    max_value=5,
                    value=3,
                    key=f"career_{skill}"
                )

        submitted = st.form_submit_button(
            "✦ Analyze Career Matches",
            use_container_width=True
        )

    if submitted:

        results = []

        for career, requirements in career_skills.items():

            total_required = sum(requirements.values())

            matched_score = sum(
                min(student_skills.get(skill, 0), required)
                for skill, required in requirements.items()
            )

            match = (
                matched_score / total_required * 100
                if total_required > 0
                else 0
            )

            results.append({
                "Career": career,
                "Skill Match (%)": round(match, 2)
            })

        results_df = pd.DataFrame(results).sort_values(
            "Skill Match (%)",
            ascending=False
        )

        section("Your career matches")

        best_match = results_df.iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            card(
                "BEST MATCH",
                best_match["Career"],
                "Highest skill alignment"
            )

        with col2:
            card(
                "MATCH SCORE",
                f"{best_match['Skill Match (%)']:.1f}%",
                "Skills aligned with this career"
            )

        with col3:
            card(
                "CAREERS ANALYZED",
                len(results_df),
                "Profiles compared"
            )

        st.markdown("")
        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        chart_df = results_df.set_index("Career")

        st.bar_chart(
            chart_df,
            y="Skill Match (%)"
        )

        st.caption(
            "Match scores represent skill alignment, not employment probabilities."
        )


# =========================
# SKILL GAP ANALYSIS
# =========================

elif page == "Skill Gap Analysis":

    banner(
        "Skill Gap Intelligence",
        "Identify the skills to develop for your selected career path."
    )

    selected_career = st.selectbox(
        "Choose your target career",
        list(career_skills.keys())
    )

    required_skills = career_skills[selected_career]

    with st.form("skill_gap_form"):

        section(f"Skills required for {selected_career}")

        student_skills = {}

        skill_list = list(required_skills.items())

        for index, (skill, required) in enumerate(skill_list):

            if index % 2 == 0:
                col1, col2 = st.columns(2)

            with col1 if index % 2 == 0 else col2:
                student_skills[skill] = st.slider(
                    f"{skill} — Current Level",
                    min_value=0,
                    max_value=5,
                    value=2,
                    key=f"gap_{selected_career}_{skill}"
                )

        submitted = st.form_submit_button(
            "✦ Generate Skill Gap Report",
            use_container_width=True
        )

    if submitted:

        gap_results = []

        for skill, required in required_skills.items():

            current = student_skills[skill]
            gap = max(required - current, 0)

            status = (
                "Needs Improvement"
                if gap > 0
                else "Requirement Met"
            )

            gap_results.append({
                "Skill": skill,
                "Current Level": current,
                "Required Level": required,
                "Gap": gap,
                "Status": status
            })

        gap_df = pd.DataFrame(gap_results)

        total_skills = len(gap_df)
        met_skills = int((gap_df["Gap"] == 0).sum())
        missing_skills = gap_df[gap_df["Gap"] > 0]
        readiness = (
            met_skills / total_skills * 100
            if total_skills > 0
            else 0
        )

        section("Skill gap overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            card(
                "SKILLS ANALYZED",
                total_skills,
                "Required skills in this profile"
            )

        with col2:
            card(
                "SKILLS ACHIEVED",
                met_skills,
                "Requirements currently met"
            )

        with col3:
            card(
                "SKILL ALIGNMENT",
                f"{readiness:.1f}%",
                "Current vs required levels"
            )

        st.markdown("")
        st.progress(readiness / 100)

        section("Detailed skill gap report")

        st.dataframe(
            gap_df,
            use_container_width=True,
            hide_index=True
        )

        section("Current vs required skill levels")

        chart_df = gap_df.set_index("Skill")[
            ["Current Level", "Required Level"]
        ]

        st.bar_chart(chart_df)

        section("Personalized improvement plan")

        if missing_skills.empty:

            st.success(
                "Excellent! Your current ratings meet all the selected "
                "career skill requirements."
            )

        else:

            for _, row in missing_skills.iterrows():

                skill = row["Skill"]
                gap = row["Gap"]
                resource = learning_resources.get(
                    skill,
                    "Practice this skill through projects and guided exercises."
                )

                with st.expander(
                    f"📌 {skill} — {gap} level(s) to improve",
                    expanded=True
                ):
                    st.markdown(f"**Current level:** {row['Current Level']}")
                    st.markdown(f"**Required level:** {row['Required Level']}")
                    st.markdown(f"**Recommended resource:** {resource}")


# =========================
# FOOTER
# =========================

st.markdown("""
<div class="ciq-footer">
    CampusIQ &nbsp;•&nbsp; AI-Powered Student Intelligence System &nbsp;•&nbsp; MCA PBL
</div>
""", unsafe_allow_html=True)
