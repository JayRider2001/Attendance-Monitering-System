import os, pathlib
import streamlit as st
import os, datetime, json, sys, pathlib, shutil
import pandas as pd
import streamlit as st
import cv2
import face_recognition
import numpy as np
from PIL import Image
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import uuid
import sqlite3
from twilio.rest import Client
import os

########################################################################################################################
# The Root Directory of the project
SMTP_SERVER = 'smtp.gmail.com'
SMTP_PORT = '587'
SENDER_EMAIL = 'n99124219@gmail.com'
SENDER_PASSWORD = 'XNate@123'

# parent_emails = {
#     "Elon": "pratikraut155@gmail.com",
#     "Bill": "pratikraut155@gmail.com",
#     "Om": "omahirkar2674@gmail.com",
#     "Prasanna": "starkinternational90@gmail.com",
#     "Sundar": "pratikraut155@gmail.com"
#     # ... other visitor-parent mappings
# }
parent_phone_numbers = {
    "Om": "+917066743542",
    "Prasanna(30)": "+917387276284",
    "Pratik": "+919284329508",
    "Nilesh": "+917972324685",
    '46030': "+917387276284",
    '46032': "+919284329508"


    # ... other entries
}

account_sid = "AC871db51327553c30fb08d6f526d24865"
auth_token = "8773299b3b99ed5e809aeab2c54ea8f4"
twilio_phone_number = '+16504899468'


DEFAULTER_THRESHOLD = 3

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

LOG_CONFIG = os.path.join(ROOT_DIR, 'logging.yml')

STREAMLIT_STATIC_PATH = pathlib.Path(st.__path__[0]) / 'static'

## We create a downloads directory within the streamlit static asset directory and we write output files to it
DOWNLOADS_PATH = (STREAMLIT_STATIC_PATH / "downloads")
if not DOWNLOADS_PATH.is_dir():
    DOWNLOADS_PATH.mkdir()

LOG_DIR = (STREAMLIT_STATIC_PATH / "logs")
if not LOG_DIR.is_dir():
    LOG_DIR.mkdir()

OUT_DIR = (STREAMLIT_STATIC_PATH / "output")
if not OUT_DIR.is_dir():
    OUT_DIR.mkdir()

VISITOR_DB = os.path.join(ROOT_DIR, "visitor_database")
# st.write(VISITOR_DB)

if not os.path.exists(VISITOR_DB):
    os.mkdir(VISITOR_DB)

VISITOR_HISTORY = os.path.join(ROOT_DIR, "visitor_history")
# st.write(VISITOR_HISTORY)

if not os.path.exists(VISITOR_HISTORY):
    os.mkdir(VISITOR_HISTORY)
########################################################################################################################
## Defining Parameters

COLOR_DARK  = (0, 0, 153)
COLOR_WHITE = (255, 255, 255)
COLS_INFO   = ['Name']
COLS_ENCODE = [f'v{i}' for i in range(128)]

## Database
data_path       = VISITOR_DB
file_db         = 'visitors_db.csv'         ## To store user information
file_history    = 'visitors_history.csv'    ## To store visitor history information

## Image formats allowed
allowed_image_type = ['.png', 'jpg', '.jpeg']
################################################### Defining Function ##############################################
def initialize_data():
    if os.path.exists(os.path.join(data_path, file_db)):
        # st.info('Database Found!')
        df = pd.read_csv(os.path.join(data_path, file_db))

    else:
        # st.info('Database Not Found!')
        df = pd.DataFrame(columns=COLS_INFO + COLS_ENCODE)
        df.to_csv(os.path.join(data_path, file_db), index=False)

    return df

#################################################################
def add_data_db(df_visitor_details):
    try:
        df_all = pd.read_csv(os.path.join(data_path, file_db))

        if not df_all.empty:
            df_all = df_all.append(df_visitor_details, ignore_index=False)
            df_all.drop_duplicates(keep='first', inplace=True)
            df_all.reset_index(inplace=True, drop=True)
            df_all.to_csv(os.path.join(data_path, file_db), index=False)
            st.success('Details Added Successfully!')
        else:
            df_visitor_details.to_csv(os.path.join(data_path, file_db), index=False)
            st.success('Initiated Data Successfully!')

    except Exception as e:
        st.error(e)

#################################################################
# convert opencv BRG to regular RGB mode
def BGR_to_RGB(image_in_array):
    return cv2.cvtColor(image_in_array, cv2.COLOR_BGR2RGB)

#################################################################
def findEncodings(images):
    encode_list = []

    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encode_list.append(encode)

    return encode_list

#################################################################
def face_distance_to_conf(face_distance, face_match_threshold=0.6):
    if face_distance > face_match_threshold:
        range = (1.0 - face_match_threshold)
        linear_val = (1.0 - face_distance) / (range * 2.0)
        return linear_val
    else:
        range = face_match_threshold
        linear_val = 1.0 - (face_distance / (range * 2.0))
        return linear_val + ((1.0 - linear_val) * np.power(
            (linear_val - 0.5) * 2, 0.2))

#################################################################
def attendance(id, name):
    f_p = os.path.join(VISITOR_HISTORY, file_history)

    now = datetime.datetime.now()
    dtString = now.strftime('%Y-%m-%d %H:%M:%S')
    df_attendance_temp = pd.DataFrame(data={"id": [id],
                                             "visitor_name": [name],
                                             "Timing": [dtString]
                                            })

    if not os.path.isfile(f_p):
        df_attendance_temp.to_csv(f_p, index=False)
    else:
        df_attendance = pd.read_csv(f_p)
        last_visit = df_attendance.loc[df_attendance['visitor_name'] == name, 'Timing'].max()
        if not pd.isnull(last_visit):
            last_visit_datetime = datetime.datetime.strptime(str(last_visit), '%Y-%m-%d %H:%M:%S')
            time_diff = now - last_visit_datetime
            if time_diff.total_seconds() < 3600:  # Less than 1 hour
                return
        df_attendance = df_attendance.append(df_attendance_temp)
        df_attendance.to_csv(f_p, index=False)


# Function to send email
def send_email(recipient_email, subject, body):
    """
    Sends an email to the given recipient.
    """
    try:
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = SENDER_EMAIL
        msg['To'] = recipient_email

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()  # Enable TLS encryption
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)

        print(f"Email sent to {recipient_email}")  # Replace with proper logging in a production environment
    except Exception as e:
        print(f"Error sending email: {e}")  # Replace with proper logging in a production environment

        

def generate_defaulter_list():
    """Generates a list of defaulters who haven't been marked present in the last DEFAULTER_THRESHOLD days."""
        
    f_p = os.path.join(VISITOR_HISTORY, file_history)
    
    if not os.path.isfile(f_p):
        return pd.DataFrame(columns=["visitor_name"])  # Empty DataFrame if no history

    df_attendance = pd.read_csv(f_p)
    now = datetime.datetime.now()

    # Filter for defaulters based on the threshold
    df_defaulters = df_attendance.groupby("visitor_name").agg(
        last_visit=("Timing", "max")
    ).reset_index()

    df_defaulters["last_visit"] = pd.to_datetime(df_defaulters["last_visit"])
    df_defaulters["days_since_last_visit"] = (now - df_defaulters["last_visit"]).dt.days

    return df_defaulters[df_defaulters["days_since_last_visit"] > DEFAULTER_THRESHOLD]["visitor_name"].tolist()

    defaulters_with_emails = []
    for defaulter in defaulters:
        # Fetch parent's email from database (replace with your actual database lookup logic)
        parent_email = get_parent_email_from_database(defaulter) 
        if parent_email:
            defaulters_with_emails.append((defaulter, parent_email))

    # Send email notifications to parents
    for defaulter, parent_email in defaulters_with_emails:
        subject = "Attendance Notification"
        body = f"Dear Parent,\n\nThis is to inform you that your child, {defaulter}, has not been attending lectures regularly. Please ensure their attendance."
        send_email(parent_email, subject, body)

    return defaulters  # Only return the defaulter names as before

  

#################################################################
def view_attendace():
    f_p = os.path.join(VISITOR_HISTORY, file_history)
    # st.write(f_p)
    df_attendace_temp = pd.DataFrame(columns=["id",
                                              "visitor_name", "Timing"])

    if not os.path.isfile(f_p):
        df_attendace_temp.to_csv(f_p, index=False)
    else:
        df_attendace_temp = pd.read_csv(f_p)

    df_attendace = df_attendace_temp.sort_values(by='Timing',
                                                 ascending=False)
    df_attendace.reset_index(inplace=True, drop=True)

    st.write(df_attendace)

    if df_attendace.shape[0]>0:
        id_chk  = df_attendace.loc[0, 'id']
        id_name = df_attendace.loc[0, 'visitor_name']

        selected_img = st.selectbox('Search Image using ID',
                                    options=['None']+list(df_attendace['id']))

        avail_files = [file for file in list(os.listdir(VISITOR_HISTORY))
                       if ((file.endswith(tuple(allowed_image_type))) &
                                                                              (file.startswith(selected_img) == True))]

        if len(avail_files)>0:
            selected_img_path = os.path.join(VISITOR_HISTORY,
                                             avail_files[0])
            #st.write(selected_img_path)

            ## Displaying Image
            st.image(Image.open(selected_img_path))

def create_database_and_table():
    """Creates the database and table if they don't exist."""
    conn = sqlite3.connect('your_database_file.db')  # Replace with your database file name
    cursor = conn.cursor()

    # Create table if it doesn't exist
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS student_data (
            visitor_name TEXT PRIMARY KEY,
            parent_email TEXT
        )
    ''')

    conn.commit()
    conn.close()

def get_parent_email_from_database(visitor_name):
    return parent_emails.get(visitor_name, None)
    """
    Fetches the parent email address associated with the given visitor name from the database.
    """
    try:
        conn = sqlite3.connect('your_database_file.db')
        cursor = conn.cursor()

        cursor.execute("SELECT parent_email FROM student_data WHERE visitor_name = ?", (visitor_name,))
        result = cursor.fetchone()

        conn.close()
        return result[0] if result else None
    except sqlite3.OperationalError:  # Catches errors if the database or table doesn't exist
        create_database_and_table()
        return get_parent_email_from_database(visitor_name)  # Retry after creating database


def send_email(to_email, subject, body):
    sender_email = "n99124219@gmail.com"
    sender_password = "XNate@123"

    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = to_email
    msg["Subject"] = subject

    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, to_email, msg.as_string())
        server.close()
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False

def notify_defaulters(defaulters):
    for _, row in defaulters.iterrows():
        student_name = row['visitor_name']
        parent_email = get_parent_email(student_name)
        if parent_email:
            subject = f"Attendance Alert: {student_name}"
            body = f"Dear Parent,\n\nThis is to inform you that your child, {student_name}, has not attended lectures for more than the specified threshold days.\n\nPlease ensure they attend the classes regularly.\n\nThank you."
            send_email(parent_email, subject, body)

def get_parent_email(student_name):
    # Placeholder function to get parent's email from the database.
    # You need to implement this based on your actual database structure.
    # For example, it can be a simple lookup from a dictionary or a query to a database.
    parent_email_dict = {
        "Student A": "parentA@example.com",
        "Student B": "parentB@example.com",
    }
    return parent_email_dict.get(student_name, None)

def add_visitor(name, email, file, parent_email):
    try:
        image = Image.open(file)
        image = image.convert('RGB')
        image_np = np.array(image)
        face_locations = face_recognition.face_locations(image_np)

        if len(face_locations) != 1:
            st.error("Please upload a clear image with a single face.")
            return

        encoding = face_recognition.face_encodings(image_np, face_locations)[0]
        visitor_id = str(uuid.uuid4())
        data = {'id': visitor_id, 'visitor_name': name, 'email': email, 'parent_email': parent_email}
        for i, enc in enumerate(encoding):
            data[f'enc_{i+1}'] = enc

        df = pd.DataFrame(data, index=[0])
        df.to_csv(os.path.join(VISITOR_HISTORY, file_history), mode='a', header=not os.path.exists(os.path.join(VISITOR_HISTORY, file_history)), index=False)
        st.success(f"Visitor '{name}' added successfully!")
    except Exception as e:
        st.error(f"An error occurred while adding the visitor: {e}")

def send_sms(recipient_phone_number, message):
    """
    Sends an SMS message by Dr Babasaheb Ambedkar Technological University.
    """
    client = Client(account_sid, auth_token)

    message = client.messages.create(
        body=message,
        from_=twilio_phone_number,
        to=recipient_phone_number
    )

def get_parent_phone_number_from_database(visitor_name):
    return parent_phone_numbers.get(visitor_name)



########################################################################################################################