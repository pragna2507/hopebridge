# HopeBridge

Medical equipment donation platform connecting donors, NGOs, and patients, with admin verification and inventory management.

## Features

- Donor, NGO, and admin roles with separate logins
- Admin verification of donated equipment (BP machines, sugar machines, wheelchairs, and more)
- Inventory management
- Home delivery or pickup requests

## Tech Stack

- Frontend: HTML, CSS, JavaScript
- Backend: Python, Flask
- Database: MySQL

## Setup

1. Clone the repository:

   git clone https://github.com/praagna2507/hopebridge.git
   cd hopebridge

2. Create and activate a virtual environment:

   python -m venv venv
   venv\Scripts\activate

3. Install the dependencies:

   pip install flask mysql-connector-python opencv-python

4. Create the database by running `schema.sql` in MySQL.

5. Create a `.env` file with your settings (see below).

6. Run the app:

   python app.py

## Environment Variables

Create a `.env` file in the project root:

DB_HOST=localhost
DB_USER=your_username
DB_PASSWORD=your_password
DB_NAME=hopebridge
SECRET_KEY=your_secret_key

## Note on Face Data

Face data is not included in this repository. If the face recognition feature needs it, generate your own by running the enrollment step in the app.

## Author

Pragna D
