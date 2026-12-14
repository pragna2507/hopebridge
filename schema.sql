-- schema.sql
-- Run this file first in MySQL Workbench to create your database.

CREATE DATABASE IF NOT EXISTS hopebridge_db;
USE hopebridge_db;

-- 1. USERS TABLE (donors, ngo/needy people, admin)
CREATE TABLE users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(150) NOT NULL,
    email VARCHAR(150) NOT NULL UNIQUE,
    phone VARCHAR(20),
    password VARCHAR(255) NOT NULL,
    role ENUM('donor', 'ngo', 'admin') NOT NULL,
    address VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. EQUIPMENT / DONATIONS TABLE
CREATE TABLE equipment (
    id INT AUTO_INCREMENT PRIMARY KEY,
    donor_id INT NOT NULL,
    name VARCHAR(150) NOT NULL,
    category VARCHAR(100),
    description TEXT,
    condition_status VARCHAR(50),
    quantity INT DEFAULT 1,
    pickup_address VARCHAR(255),
    image_path VARCHAR(255),
    status ENUM('Pending', 'Accepted', 'Rejected', 'Transferred') DEFAULT 'Pending',
    admin_feedback VARCHAR(255),
    visible BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (donor_id) REFERENCES users(id)
);

-- 3. REQUESTS TABLE (NGO/needy person requesting equipment)
CREATE TABLE requests (
    id INT AUTO_INCREMENT PRIMARY KEY,
    equipment_id INT NOT NULL,
    requester_id INT NOT NULL,
    option_type ENUM('Home Delivery', 'Self Pickup') NOT NULL,
    status ENUM('Pending', 'Approved', 'Rejected') DEFAULT 'Pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (equipment_id) REFERENCES equipment(id),
    FOREIGN KEY (requester_id) REFERENCES users(id)
);

-- 4. NOTIFICATIONS TABLE
CREATE TABLE notifications (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    message VARCHAR(255) NOT NULL,
    is_read BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);
show tables;