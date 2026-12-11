from pathlib import Path
from datetime import datetime
import hashlib, hmac, secrets, sqlite3, io
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

DB = Path(__file__).parent / "edutrack.db"
FEATURES = ["study_hours_per_day","attendance_percentage","assignment_average","internal_marks","previous_score","sleep_hours","extracurricular_activities"]
NUMERIC = FEATURES[:-1]
st.set_page_config(page_title="SPPU DOT", page_icon="🎓", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.block-container{max-width:1450px;padding-top:1.5rem}
.hero{padding:25px 29px;border-radius:20px;background:linear-gradient(120deg,#10233f,#175274,#21818a);color:#fff;margin-bottom:20px}
.hero h1{font-family:Manrope,sans-serif;color:#fff;margin:0;font-size:2rem}
.hero p{color:#dcecf6;margin:5px 0 0}
.metric{background:var(--secondary-background-color);border:1px solid rgba(120,130,150,.2);border-radius:15px;padding:16px}
.metric small{opacity:.7}.metric strong{display:block;font-size:1.8rem;font-family:Manrope,sans-serif}
</style>
""", unsafe_allow_html=True)

def connect():
    return sqlite3.connect(DB, check_same_thread=False)

def hash_pw(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 180000).hex()
    return salt, digest

def verify_pw(password, salt, digest):
    return hmac.compare_digest(hash_pw(password, salt)[1], digest)

def init_db():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
            salt TEXT NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

        con.execute("""CREATE TABLE IF NOT EXISTS students(
            student_id TEXT PRIMARY KEY, name TEXT NOT NULL, class_name TEXT DEFAULT '',
            study_hours_per_day REAL, attendance_percentage REAL, assignment_average REAL,
            internal_marks REAL, previous_score REAL, sleep_hours REAL,
            extracurricular_activities TEXT, final_score REAL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

        # Create the demo admin account only if no users exist.
        count = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            salt, digest = hash_pw("Admin@123")
            con.execute(
                "INSERT INTO users(username,salt,password_hash,role) VALUES(?,?,?,'Admin')",
                ("admin", salt, digest)
            )

        # Load the CSV from the same folder as app.py.
        csv_path = Path(__file__).parent / "student_performance.csv"

        if not csv_path.exists():
            st.error(
                "student_performance.csv was not found. "
                "Place it in the same GitHub folder as app.py."
            )
            return

        try:
            starter = pd.read_csv(csv_path)

            required_columns = [
                "student_id",
                "study_hours_per_day",
                "attendance_percentage",
                "assignment_average",
                "internal_marks",
                "previous_score",
                "sleep_hours",
                "extracurricular_activities",
                "final_score"
            ]

            missing_columns = [
                column for column in required_columns
                if column not in starter.columns
            ]
            if missing_columns:
                raise ValueError(
                    "CSV is missing these columns: "
                    + ", ".join(missing_columns)
                )

            # Import missing IDs on every startup; existing IDs are not duplicated.
            for _, row in starter.iterrows():
                con.execute(
                    """INSERT OR IGNORE INTO students (
                        student_id, name, class_name,
                        study_hours_per_day, attendance_percentage,
                        assignment_average, internal_marks, previous_score,
                        sleep_hours, extracurricular_activities, final_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(row["student_id"]),
                        f"Student {row['student_id']}",
                        "TY Data Science",
                        float(row["study_hours_per_day"]),
                        float(row["attendance_percentage"]),
                        float(row["assignment_average"]),
                        float(row["internal_marks"]),
                        float(row["previous_score"]),
                        float(row["sleep_hours"]),
                        str(row["extracurricular_activities"]),
                        float(row["final_score"])
                    )
                )

        except Exception as error:
            st.error(f"Unable to import student_performance.csv: {error}")

def read_students():
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM students ORDER BY student_id", con)

def safe_num(v, low, high, label):
    x = float(v)
    if not low <= x <= high:
        raise ValueError(f"{label} must be between {low} and {high}.")
    return x

def make_pdf(df):
    buff = io.BytesIO()
    doc = SimpleDocTemplate(buff, pagesize=A4, rightMargin=34, leftMargin=34, topMargin=35, bottomMargin=35)
    styles = getSampleStyleSheet()
    story = [Paragraph("EduTrack — Student Performance Report", styles["Title"]),
             Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}", styles["Normal"]),
             Spacer(1, 12)]
    if df.empty:
        story.append(Paragraph("No student records are available.", styles["Normal"]))
    else:
        summary = [
            ["Total students", str(len(df)), "Average score", f"{df.final_score.mean():.1f}/100"],
            ["Average attendance", f"{df.attendance_percentage.mean():.1f}%", "Pass rate", f"{(df.final_score.ge(40).mean()*100):.1f}%"]
        ]
        t = Table(summary, colWidths=[105,80,105,80])
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#eaf2f8")),
                               ("GRID",(0,0),(-1,-1),.5,colors.white),("PADDING",(0,0),(-1,-1),8)]))
        story += [t, Spacer(1,15), Paragraph("Student Records", styles["Heading2"])]
        rows = [["ID","Name","Class","Attendance","Final score"]]
        for _, r in df.head(35).iterrows():
            rows.append([str(r.student_id), str(r.name)[:18], str(r.class_name)[:14],
                         f"{r.attendance_percentage:.1f}%", f"{r.final_score:.1f}"])
        table = Table(rows, repeatRows=1, colWidths=[65,115,100,90,75])
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#174a72")),
                                   ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#cbd5e1")),
                                   ("FONTSIZE",(0,0),(-1,-1),8),("PADDING",(0,0),(-1,-1),5)]))
        story.append(table)
        if len(df) > 35:
            story.append(Spacer(1,8))
            story.append(Paragraph(f"Showing first 35 of {len(df)} records in this PDF. Export CSV for the full dataset.", styles["Italic"]))
    doc.build(story)
    buff.seek(0)
    return buff.getvalue()

init_db()
if "user" not in st.session_state:
    st.session_state.user = None

def login_screen():
    st.markdown('<div class="hero"><h1>🎓 Department Of Technology</h1><p>Student performance, academic insights and reporting — in one place.</p></div>', unsafe_allow_html=True)
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.subheader("Welcome...")
        st.write("Sign in to manage student records and view academic performance.")
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
            if submitted:
                with connect() as con:
                    row = con.execute("SELECT username,salt,password_hash,role FROM users WHERE username=?",
                                      (username.strip(),)).fetchone()
                if row and verify_pw(password, row[1], row[2]):
                    st.session_state.user = {"username":row[0],"role":row[3]}
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")
    with right:
        st.info("**First-time demo login**\n\nUsername: `admin`\n\nPassword: `Admin@123`\n\nAfter signing in, create a personal admin password and teacher accounts. Change the demo password before using any real information.")
        st.caption("This application runs locally on your computer. It is a student project prototype, not a hardened production identity system.")

if not st.session_state.user:
    login_screen()
    st.stop()

user = st.session_state.user
with st.sidebar:
    st.markdown("## 🎓 Department Of Technology")
    st.caption("College management portal")
    st.write(f"Signed in: **{user['username']}**")
    st.caption(f"Role: Shubham & Khubeb")
    page = st.radio("NAVIGATION", ["Dashboard","Student Records","Performance Analysis","ML Prediction","PDF Reports","Account & Users"])
    if st.button("Sign out", use_container_width=True):
        st.session_state.user = None
        st.rerun()
    st.divider()
    st.caption("Database: local SQLite file")

st.markdown('<div class="hero"><h1>Student Performance Analysis</h1><p>Manage student information, understand performance patterns and generate reports.</p></div>', unsafe_allow_html=True)
df = read_students()

if page == "Dashboard":
    a,b,c,d = st.columns(4)
    vals = [("Total students",f"{len(df)}"),("Average score",f"{df.final_score.mean():.1f}" if len(df) else "—"),
            ("Average attendance",f"{df.attendance_percentage.mean():.1f}%" if len(df) else "—"),
            ("Pass rate",f"{df.final_score.ge(40).mean()*100:.1f}%" if len(df) else "—")]
    for col,(label,val) in zip([a,b,c,d],vals):
        with col: st.markdown(f'<div class="metric"><small>{label}</small><strong>{val}</strong><small>Current database</small></div>',unsafe_allow_html=True)
    if len(df):
        x,y = st.columns(2)
        with x: st.plotly_chart(px.histogram(df,x="final_score",nbins=18,title="Final score distribution",color_discrete_sequence=["#2385a5"]),use_container_width=True)
        with y:
            bands = pd.cut(df.final_score,[-.01,39.99,49.99,59.99,69.99,79.99,100],labels=["Below 40","40–49","50–59","60–69","70–79","80–100"])
            cnt = bands.value_counts().reindex(["Below 40","40–49","50–59","60–69","70–79","80–100"]).fillna(0).rename_axis("Score band").reset_index(name="Students")
            st.plotly_chart(px.pie(cnt,names="Score band",values="Students",hole=.55,title="Score bands"),use_container_width=True)
        st.subheader("Recent student records")
        st.dataframe(df[["student_id","name","class_name","attendance_percentage","final_score"]].tail(12),use_container_width=True,hide_index=True)
    else: st.info("No records yet. Add students in Student Records.")

elif page == "Student Records":
    st.subheader("Student Records")
    st.caption("Admins and teachers can add student records. Only admins can delete records.")
    with st.expander("＋ Add student",expanded=False):
        with st.form("add_student"):
            c1,c2,c3 = st.columns(3)
            sid = c1.text_input("Student ID")
            name = c2.text_input("Student name")
            cls = c3.text_input("Class / Division", "TY Data Science")
            c4,c5,c6 = st.columns(3)
            study = c4.number_input("Study hours/day",0.0,24.0,3.0,.5)
            att = c5.number_input("Attendance (%)",0.0,100.0,80.0,1.0)
            assign = c6.number_input("Assignment average",0.0,100.0,70.0,1.0)
            c7,c8,c9 = st.columns(3)
            internal = c7.number_input("Internal marks",0.0,100.0,65.0,1.0)
            prev = c8.number_input("Previous score",0.0,100.0,65.0,1.0)
            sleep = c9.number_input("Sleep hours",0.0,24.0,7.0,.5)
            c10,c11 = st.columns(2)
            activity = c10.selectbox("Extracurricular activities",["Yes","No"])
            final = c11.number_input("Final score",0.0,100.0,65.0,1.0)
            if st.form_submit_button("Save student",type="primary",use_container_width=True):
                if not sid.strip() or not name.strip(): st.error("Student ID and name are required.")
                else:
                    try:
                        with connect() as con:
                            con.execute("""INSERT INTO students(student_id,name,class_name,study_hours_per_day,attendance_percentage,assignment_average,internal_marks,previous_score,sleep_hours,extracurricular_activities,final_score) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                                (sid.strip(),name.strip(),cls.strip(),study,att,assign,internal,prev,sleep,activity,final))
                        st.success("Student saved permanently in the local database."); st.rerun()
                    except sqlite3.IntegrityError: st.error("That student ID already exists.")
    if not df.empty:
        search = st.text_input("Search by ID, name or class")
        shown = df[df.astype(str).apply(lambda col: col.str.contains(search,case=False,na=False)).any(axis=1)] if search else df
        st.dataframe(shown,use_container_width=True,hide_index=True)
        st.download_button("Download student CSV",shown.to_csv(index=False).encode(), "students.csv","text/csv")
        if user["role"] == "Admin":
            st.markdown("**Admin: delete a student record**")
            chosen = st.selectbox("Select student ID",[""]+shown.student_id.tolist())
            if chosen and st.button("Delete selected record"):
                with connect() as con: con.execute("DELETE FROM students WHERE student_id=?",(chosen,))
                st.success("Record deleted."); st.rerun()
    else: st.info("No student records are available.")

elif page == "Performance Analysis":
    st.subheader("Performance Analysis")
    if len(df) < 3: st.info("Add at least three records to view analysis.")
    else:
        variable = st.selectbox("Compare final score with",NUMERIC)
        st.plotly_chart(px.scatter(df,x=variable,y="final_score",color="extracurricular_activities",hover_data=["student_id","name"],trendline="ols",title=f"{variable.replace('_',' ').title()} vs final score"),use_container_width=True)
        st.plotly_chart(px.imshow(df[NUMERIC+["final_score"]].corr(),text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",title="Correlation heatmap"),use_container_width=True)
        st.caption("Correlation is an association, not proof of cause and effect.")

elif page == "ML Prediction":
    st.subheader("Random Forest score estimate")
    st.warning("Educational estimate only — not an official grade or a decision-making tool.")
    if len(df) < 20: st.info("At least 20 student records are required to train this demo model.")
    else:
        prep = ColumnTransformer([("activity",OneHotEncoder(handle_unknown="ignore"),["extracurricular_activities"])],remainder="passthrough")
        model = Pipeline([("prep",prep),("rf",RandomForestRegressor(n_estimators=150,random_state=42,min_samples_leaf=2))])
        X=df[FEATURES]; target=df.final_score
        Xtr,Xte,ytr,yte=train_test_split(X,target,test_size=.2,random_state=42)
        model.fit(Xtr,ytr); pred=model.predict(Xte)
        p1,p2,p3=st.columns(3)
        p1.metric("MAE",f"{mean_absolute_error(yte,pred):.2f}")
        p2.metric("RMSE",f"{mean_squared_error(yte,pred)**.5:.2f}")
        p3.metric("R²",f"{r2_score(yte,pred):.3f}")
        with st.form("predict"):
            q1,q2,q3=st.columns(3)
            study=q1.number_input("Study hours/day",0.0,24.0,3.0,.5)
            att=q2.number_input("Attendance (%)",0.0,100.0,80.0,1.0)
            assign=q3.number_input("Assignment average",0.0,100.0,70.0,1.0)
            q4,q5,q6=st.columns(3)
            internal=q4.number_input("Internal marks",0.0,100.0,65.0,1.0)
            previous=q5.number_input("Previous score",0.0,100.0,65.0,1.0)
            sleep=q6.number_input("Sleep hours",0.0,24.0,7.0,.5)
            activity=st.selectbox("Extracurricular activities",["Yes","No"])
            go=st.form_submit_button("Estimate score",type="primary")
            if go:
                row=pd.DataFrame([{"study_hours_per_day":study,"attendance_percentage":att,"assignment_average":assign,"internal_marks":internal,"previous_score":previous,"sleep_hours":sleep,"extracurricular_activities":activity}])
                score=float(max(0,min(100,model.predict(row)[0])))
                st.success(f"Estimated score: {score:.1f} / 100")

elif page == "PDF Reports":
    st.subheader("Download PDF report")
    st.write("Generate a PDF summary containing key academic indicators and a student record table.")
    if df.empty: st.info("Add student records before creating a report.")
    else:
        st.write(f"Current report includes **{len(df)}** student records. The PDF lists up to 35 records; use CSV export for the full dataset.")
        if st.button("Generate PDF report",type="primary"):
            st.session_state.pdf_report = make_pdf(df)
            st.success("Your PDF report is ready.")
        if "pdf_report" in st.session_state:
            st.download_button("⬇ Download PDF report",st.session_state.pdf_report,"EduTrack_Student_Report.pdf","application/pdf")

elif page == "Account & Users":
    st.subheader("Account & Users")
    st.markdown("**Change your password**")
    with st.form("change_password"):
        old=st.text_input("Current password",type="password")
        new=st.text_input("New password",type="password")
        confirm=st.text_input("Confirm new password",type="password")
        if st.form_submit_button("Update password"):
            with connect() as con:
                row=con.execute("SELECT salt,password_hash FROM users WHERE username=?",(user["username"],)).fetchone()
                if not verify_pw(old,row[0],row[1]): st.error("Current password is incorrect.")
                elif len(new)<8: st.error("Use at least 8 characters.")
                elif new!=confirm: st.error("New passwords do not match.")
                else:
                    salt,digest=hash_pw(new)
                    con.execute("UPDATE users SET salt=?,password_hash=? WHERE username=?",(salt,digest,user["username"]))
                    st.success("Password updated.")
    if user["role"]=="Admin":
        st.divider(); st.markdown("**Admin: create a teacher account**")
        with st.form("create_teacher"):
            uname=st.text_input("Teacher username")
            pw=st.text_input("Temporary password (8+ characters)",type="password")
            if st.form_submit_button("Create teacher account"):
                if not uname.strip() or len(pw)<8: st.error("Enter a username and password with at least 8 characters.")
                else:
                    salt,digest=hash_pw(pw)
                    try:
                        with connect() as con:
                            con.execute("INSERT INTO users(username,salt,password_hash,role) VALUES(?,?,?,'Teacher')",(uname.strip(),salt,digest))
                        st.success(f"Teacher account '{uname}' created. Share the temporary password securely and ask the teacher to change it.")
                    except sqlite3.IntegrityError: st.error("That username already exists.")
        with connect() as con:
            users=pd.read_sql_query("SELECT username,role,created_at FROM users ORDER BY username",con)
        st.markdown("**Registered accounts**")
        st.dataframe(users,use_container_width=True,hide_index=True)
    else:
        st.info("Teacher accounts can update their own password. Contact the project administrator for account management.")

st.divider()
st.caption("EduTrack College Portal · Local SQLite storage · Student project prototype")
