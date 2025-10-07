import sys
import math
import pandas as pd
import numpy as np
import datetime
import folium
import io
import os
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QTextEdit, QMessageBox,
    QFrame, QListWidget, QListWidgetItem, QComboBox, QPushButton, QLineEdit,
    QCheckBox, QTabWidget, QCalendarWidget, QTimeEdit, QSplashScreen, QProgressBar,
    QScrollArea, QGridLayout, QDateEdit, QGroupBox, QSpinBox, QDial, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QRadioButton, QButtonGroup
)
from PyQt6.QtGui import QPixmap, QMouseEvent, QFont, QColor, QPainter, QBrush, QPen, QIcon
from PyQt6.QtCore import Qt, QUrl, QDate, QTime, QTimer, QSize
from PyQt6.QtWebEngineWidgets import QWebEngineView
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

matplotlib.use('Qt5Agg')  # Set matplotlib to use Qt backend


# Time-based risk analysis visualization
class TimeRiskGraph(FigureCanvas):
    def __init__(self, width=5, height=4, dpi=100):
        # Create figure and axis
        self.fig = plt.Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        
        # Initialize with empty data
        self.clear_data()
        
    def clear_data(self):
        # Clear the figure
        self.axes.clear()
        
        # Add default labels
        self.axes.set_xlabel('Hour of Day')
        self.axes.set_ylabel('Risk Score (0-10)')
        self.axes.set_title('Safety Risk by Time of Day')
        
        # Set axis limits
        self.axes.set_xlim(0, 24)
        self.axes.set_ylim(0, 10)
        
        # Add grid lines
        self.axes.grid(True, linestyle='--', alpha=0.7)
        
        # Add risk level zones
        self.axes.axhspan(0, 3.5, alpha=0.2, color='green')
        self.axes.axhspan(3.5, 7, alpha=0.2, color='orange')
        self.axes.axhspan(7, 10, alpha=0.2, color='red')
        
        # Add time labels
        self.axes.set_xticks(range(0, 25, 3))
        self.axes.set_xticklabels(['12 AM', '3 AM', '6 AM', '9 AM', '12 PM', '3 PM', '6 PM', '9 PM', '12 AM'])
        
        # Force draw
        self.fig.tight_layout()
        self.draw()
    
    def update_data(self, location_data):
        """Update the graph with risk scores for different times of day"""
        # Clear previous data
        self.clear_data()
        
        # Generate mock time-risk data based on location attributes
        hours = list(range(24))
        risk_scores = []
        
        for hour in hours:
            # Calculate a risk score for each hour
            # Late night (22-5) highest risk
            # Morning/evening (5-9, 17-22) medium risk
            # Daytime (9-17) lowest risk
            base_score = 0
            
            # Time factor
            if 22 <= hour or hour < 5:  # Late night/early morning
                time_factor = 2.5  # Highest risk
            elif 5 <= hour < 9 or 17 <= hour < 22:  # Early morning/evening
                time_factor = 1.5  # Medium risk
            else:  # Daytime
                time_factor = 0.5  # Lowest risk
            
            # Get base crime risk from location (normalized to 0-7.5 range)
            assault_factor = location_data['assault'] / 100 * 3  # Scale to 0-3
            harassment_factor = location_data['harassment'] / 100 * 2  # Scale to 0-2
            rape_factor = location_data['rape'] / 100 * 2.5  # Scale to 0-2.5
            
            base_score = assault_factor + harassment_factor + rape_factor
            
            # Adjust for other factors
            if str(location_data['lighting']).strip().lower() == 'poor' and (hour < 6 or hour >= 18):
                lighting_factor = 1.0  # Poor lighting matters at night
            else:
                lighting_factor = 0.0
            
            if str(location_data['festival_risk']).strip().lower() == 'high' and (9 <= hour < 23):
                festival_factor = 0.8  # Festivals mainly during day/evening
            else:
                festival_factor = 0.0
                
            # Add contextual factors
            risk_score = min(base_score + time_factor + lighting_factor + festival_factor, 10)
            risk_scores.append(risk_score)
        
        # Plot the data
        self.axes.plot(hours, risk_scores, '-o', color='blue', markersize=4)
        
        # Mark highest risk times
        max_risk = max(risk_scores)
        max_risk_hours = [hours[i] for i, score in enumerate(risk_scores) if score == max_risk]
        for hour in max_risk_hours:
            self.axes.axvline(x=hour, color='red', linestyle='--', alpha=0.5)
        
        # Indicate current time if available
        current_hour = datetime.datetime.now().hour
        self.axes.axvline(x=current_hour, color='black', linestyle='-', linewidth=2, label='Current Time')
        
        # Add risk level annotation
        if max_risk < 3.5:
            risk_text = "Overall: LOW RISK"
            text_color = 'green'
        elif max_risk < 7:
            risk_text = "Overall: MEDIUM RISK"
            text_color = 'orange'
        else:
            risk_text = "Overall: HIGH RISK"
            text_color = 'red'
            
        self.axes.text(0.5, 0.95, risk_text, transform=self.axes.transAxes, 
                    ha='center', va='top', color=text_color, fontweight='bold')
        
        # Add legend and redraw
        self.axes.legend()
        self.fig.tight_layout()
        self.draw()


# Load custom fonts
def load_custom_fonts():
    QFontDatabase.addApplicationFont("fonts/Orbitron-Bold.ttf")
    QFontDatabase.addApplicationFont("fonts/Exo2-Regular.ttf")
    QFontDatabase.addApplicationFont("fonts/Rajdhani-Medium.ttf")
    
# Legal context display for safety items in different countries
class LegalContextDisplay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(300)
        
        # Load international legal data
        self.intl_data = self.load_international_data()
        
        # Create layout
        layout = QVBoxLayout(self)
        
        # Country selector
        country_layout = QHBoxLayout()
        country_label = QLabel("Country:")
        country_label.setStyleSheet("font-weight: bold;")
        self.country_combo = QComboBox()
        self.country_combo.addItems(sorted(self.intl_data['country'].unique()))
        self.country_combo.currentTextChanged.connect(self.update_legal_display)
        country_layout.addWidget(country_label)
        country_layout.addWidget(self.country_combo)
        
        # Create the table for legal information
        self.legal_table = QTableWidget()
        self.legal_table.setColumnCount(2)
        self.legal_table.setHorizontalHeaderLabels(["Safety Item", "Legal Status"])
        self.legal_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        # Emergency information
        self.emergency_info = QTextEdit()
        self.emergency_info.setReadOnly(True)
        self.emergency_info.setMaximumHeight(150)
        
        # Transportation safety
        transport_label = QLabel("Transportation Safety Options:")
        transport_label.setStyleSheet("font-weight: bold;")
        self.transport_info = QTextEdit()
        self.transport_info.setReadOnly(True)
        self.transport_info.setMaximumHeight(150)
        
        # Add widgets to layout
        layout.addLayout(country_layout)
        layout.addWidget(QLabel("<b>Safety Equipment Legal Status:</b>"))
        layout.addWidget(self.legal_table)
        layout.addWidget(QLabel("<b>Emergency Information:</b>"))
        layout.addWidget(self.emergency_info)
        layout.addWidget(transport_label)
        layout.addWidget(self.transport_info)
        
        # Fill with default country (first in list)
        if self.country_combo.count() > 0:
            self.update_legal_display(self.country_combo.currentText())
    
    def load_international_data(self):
        """Load the international legal and safety data"""
        try:
            return pd.read_csv('international_data.csv')
        except Exception as e:
            print(f"Error loading international data: {e}")
            # Return empty dataframe with expected columns
            return pd.DataFrame(columns=['country', 'region', 'pepper_spray_legal', 'stun_gun_legal', 
                                        'defensive_knife_legal', 'personal_alarm_legal', 
                                        'emergency_number', 'police_response_time_min',
                                        'tourism_safety_index', 'safe_taxi_service',
                                        'safe_public_transport_rating', 'women_legal_protection_index',
                                        'local_safety_apps'])
    
    def update_legal_display(self, country):
        """Update the display with legal information for the selected country"""
        if not country or self.intl_data.empty:
            return
            
        # Get country data
        country_data = self.intl_data[self.intl_data['country'] == country].iloc[0]
        
        # Update legal items table
        legal_items = [
            ("Pepper Spray", self.format_legal_status(country_data['pepper_spray_legal'])),
            ("Stun Gun/Taser", self.format_legal_status(country_data['stun_gun_legal'])),
            ("Defensive Knife", self.format_legal_status(country_data['defensive_knife_legal'])),
            ("Personal Safety Alarm", self.format_legal_status(country_data['personal_alarm_legal']))
        ]
        
        self.legal_table.setRowCount(len(legal_items))
        
        for i, (item, status) in enumerate(legal_items):
            self.legal_table.setItem(i, 0, QTableWidgetItem(item))
            status_item = QTableWidgetItem(status)
            
            # Color code based on legal status
            if 'Legal' in status:
                status_item.setBackground(QColor(200, 255, 200))  # Light green
            elif 'Restricted' in status:
                status_item.setBackground(QColor(255, 255, 200))  # Light yellow
            elif 'Illegal' in status:
                status_item.setBackground(QColor(255, 200, 200))  # Light red
                
            self.legal_table.setItem(i, 1, status_item)
        
        # Update emergency info
        emergency_text = f"""
        <b>Emergency Number:</b> {country_data['emergency_number']}<br>
        <b>Police Response Time:</b> ~{country_data['police_response_time_min']} minutes<br>
        <b>Women's Legal Protection Index:</b> {country_data['women_legal_protection_index']}/10<br>
        <b>Local Safety App:</b> {country_data['local_safety_apps']}
        """
        self.emergency_info.setHtml(emergency_text)
        
        # Update transportation info
        transport_text = f"""
        <b>Safe Taxi Service Level:</b> {country_data['safe_taxi_service']}<br>
        <b>Public Transportation Safety Rating:</b> {country_data['safe_public_transport_rating']}/10<br>
        <b>Tourism Safety Index:</b> {country_data['tourism_safety_index']}/10<br>
        <b>Transportation Safety Tips:</b><br>
        {self.get_transport_tips(country_data)}
        """
        self.transport_info.setHtml(transport_text)
        
    def format_legal_status(self, status):
        """Format the legal status into a user-friendly string"""
        if pd.isna(status) or not status:
            return "Unknown"
            
        status = status.lower()
        if status == 'yes' or status == 'yes_permit':
            return "Legal" if status == 'yes' else "Legal (Permit Required)"
        elif status == 'no':
            return "Illegal"
        elif status == 'restricted':
            return "Restricted (Check Local Laws)"
        else:
            return status.title()
            
    def get_transport_tips(self, country_data):
        """Generate transportation safety tips based on country data"""
        tips = []
        
        # Taxi tips
        taxi_service = country_data['safe_taxi_service']
        if taxi_service == 'low':
            tips.append("• Use only official taxis or vetted ride-share services")
            tips.append("• Share your trip details with someone you trust")
            tips.append("• Avoid unmarked or unofficial taxis")
        elif taxi_service == 'medium':
            tips.append("• Use established taxi companies or ride-sharing apps")
            tips.append("• Verify vehicle details before entering")
        else:  # high
            tips.append("• Standard taxi and ride-sharing services are generally safe")
        
        # Public transport tips
        pt_rating = country_data['safe_public_transport_rating']
        if pt_rating < 5.0:
            tips.append("• Avoid public transport late at night if possible")
            tips.append("• Stay in well-lit, populated areas of stations")
        elif pt_rating < 7.0:
            tips.append("• Public transport is moderately safe but remain vigilant")
        else:
            tips.append("• Public transportation is generally safe and reliable")
            
        return "<br>".join(tips)


# Emergency contact and information display
class EmergencyContactDisplay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(300)
        
        # Create layout
        layout = QVBoxLayout(self)
        
        # Create emergency contact card
        emergency_frame = QFrame()
        emergency_frame.setFrameShape(QFrame.Shape.StyledPanel)
        emergency_frame.setStyleSheet("background-color: #f8d7da; border-radius: 10px; padding: 10px;")
        
        emergency_layout = QVBoxLayout(emergency_frame)
        emergency_title = QLabel("EMERGENCY CONTACTS")
        emergency_title.setStyleSheet("font-weight: bold; color: #721c24; font-size: 16px;")
        
        self.emergency_number = QLabel("Police: 911")
        self.emergency_number.setStyleSheet("font-size: 20px; font-weight: bold;")
        
        self.ambulance_number = QLabel("Ambulance: 911")
        self.fire_number = QLabel("Fire: 911")
        self.women_helpline = QLabel("Women's Helpline: Not Available")
        
        emergency_layout.addWidget(emergency_title)
        emergency_layout.addWidget(self.emergency_number)
        emergency_layout.addWidget(self.ambulance_number)
        emergency_layout.addWidget(self.fire_number)
        emergency_layout.addWidget(self.women_helpline)
        
        # Create embassy information (for international travelers)
        embassy_frame = QFrame()
        embassy_frame.setFrameShape(QFrame.Shape.StyledPanel)
        embassy_frame.setStyleSheet("background-color: #d1ecf1; border-radius: 10px; padding: 10px;")
        
        embassy_layout = QVBoxLayout(embassy_frame)
        embassy_title = QLabel("EMBASSY INFORMATION")
        embassy_title.setStyleSheet("font-weight: bold; color: #0c5460; font-size: 16px;")
        
        embassy_label = QLabel("Select Your Home Country:")
        self.embassy_combo = QComboBox()
        common_countries = ["USA", "UK", "Canada", "Australia", "France", "Germany", "Japan"]
        self.embassy_combo.addItems(common_countries)
        self.embassy_combo.currentTextChanged.connect(self.update_embassy_info)
        
        self.embassy_info = QTextEdit()
        self.embassy_info.setReadOnly(True)
        self.embassy_info.setMaximumHeight(100)
        
        embassy_layout.addWidget(embassy_title)
        embassy_layout.addWidget(embassy_label)
        embassy_layout.addWidget(self.embassy_combo)
        embassy_layout.addWidget(self.embassy_info)
        
        # Add SOS button
        sos_button = QPushButton("SOS EMERGENCY")
        sos_button.setStyleSheet("""
            background-color: #dc3545; 
            color: white; 
            font-weight: bold; 
            font-size: 18px; 
            padding: 15px;
            border-radius: 8px;
        """)
        sos_button.clicked.connect(self.sos_clicked)
        
        # Add widgets to layout
        layout.addWidget(emergency_frame)
        layout.addWidget(embassy_frame)
        layout.addStretch()
        layout.addWidget(sos_button)
        
        # Initialize embassy info
        self.update_embassy_info(self.embassy_combo.currentText())
    
    def update_for_country(self, country, emergency_number="911"):
        """Update emergency contacts for the specified country"""
        self.emergency_number.setText(f"Police: {emergency_number}")
        self.ambulance_number.setText(f"Ambulance: {emergency_number}")
        self.fire_number.setText(f"Fire: {emergency_number}")
        
        # Set women's helpline based on country
        helplines = {
            "India": "1091",
            "USA": "1-800-799-7233",
            "UK": "0808 2000 247",
            "Australia": "1800 RESPECT",
            "Canada": "1-800-363-9010"
        }
        
        self.women_helpline.setText(f"Women's Helpline: {helplines.get(country, 'Not Available')}")
    
    def update_embassy_info(self, home_country):
        """Update embassy information based on traveler's home country"""
        # In a real app, this would lookup actual embassy data
        # This is simulated for demonstration
        text = f"""
        <b>{home_country} Embassy Information:</b><br>
        Phone: +1-555-EMBASSY<br>
        Emergency: +1-555-EMRGNCY<br>
        Website: {home_country.lower()}.embassy.gov
        """
        self.embassy_info.setHtml(text)
    
    def sos_clicked(self):
        """Handle SOS button click"""
        QMessageBox.critical(self, "Emergency Alert", 
                           "This would trigger an emergency call and send your location to emergency contacts in a real application.")


# Pulse animation for cities
class CityPulse(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pulses = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(60)  # 60ms refresh
        
    def add_pulse(self, x, y, color, max_radius=40):
        self.pulses.append({'x': x, 'y': y, 'current_radius': 0, 'max_radius': max_radius, 'color': color, 'alpha': 255})
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Draw all pulses
        i = 0
        while i < len(self.pulses):
            p = self.pulses[i]
            p['current_radius'] += 0.8
            p['alpha'] = max(0, 255 - (p['current_radius'] / p['max_radius']) * 255)
            
            if p['current_radius'] > p['max_radius']:
                self.pulses.pop(i)
            else:
                color = p['color']
                color.setAlpha(int(p['alpha']))
                painter.setPen(QPen(color, 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(p['x'], p['y']), p['current_radius'], p['current_radius'])
                i += 1

# Haversine formula for distance between two lat/lon points
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.asin(math.sqrt(a))

class MapLabel(QLabel):
    def __init__(self, parent, data):
        super().__init__()
        self.parent = parent
        self.data = data
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.base_pixmap = QPixmap('india_map.png').scaled(700, 700, Qt.AspectRatioMode.KeepAspectRatio)
        
        # Add map parallax effect
        self.map_offset_x = 0
        self.map_offset_y = 0
        self.parallax_timer = QTimer(self)
        self.parallax_timer.timeout.connect(self.update_parallax)
        self.parallax_timer.start(50)  # 50ms refresh
        
        # Pulse animations
        self.pulse_overlay = CityPulse(self)
        self.pulse_overlay.setGeometry(0, 0, 700, 700)
        self.pulse_timer = QTimer(self)
        self.pulse_timer.timeout.connect(self.add_random_pulse)
        self.pulse_timer.start(2000)  # New pulse every 2 seconds
        
        # Glow effect for the map
        self.glow_effect = QGraphicsDropShadowEffect()
        self.glow_effect.setBlurRadius(20)
        self.glow_effect.setColor(QColor(0, 120, 255, 160))
        self.glow_effect.setOffset(0, 0)
        self.setGraphicsEffect(self.glow_effect)
        
        # Animation for glow
        self.glow_animation = QPropertyAnimation(self.glow_effect, b"color")
        self.glow_animation.setStartValue(QColor(0, 120, 255, 160))
        self.glow_animation.setEndValue(QColor(255, 120, 0, 160))
        self.glow_animation.setDuration(8000)
        self.glow_animation.setLoopCount(-1)  # Infinite loop
        self.glow_animation.start()
        
        self.setPixmap(self.base_pixmap)
        
    def update_parallax(self):
        # Subtle movement for parallax effect
        self.map_offset_x = 5 * math.sin(QTimer.globalTime() / 1000)
        self.map_offset_y = 5 * math.cos(QTimer.globalTime() / 1000)
        self.update()
        
    def add_random_pulse(self):
        # Add random pulse to high-risk areas
        high_risk_cities = []
        for _, row in self.data.iterrows():
            risk = self.parent.calculate_danger_score(row)
            if risk > 6.0:  # Only pulse high-risk areas
                x, y = self.parent.latlon_to_pixel(row['latitude'], row['longitude'])
                high_risk_cities.append((x, y, risk))
                
        if high_risk_cities:
            x, y, risk = random.choice(high_risk_cities)
            color = QColor(255, 30, 30) if risk > 8 else QColor(255, 120, 0)
            self.pulse_overlay.add_pulse(x, y, color, max_radius=60)
    
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        
        # Apply parallax effect to base map
        painter.drawPixmap(int(self.map_offset_x), int(self.map_offset_y), self.base_pixmap)
        
        # Draw glowing heatmap overlay
        for _, row in self.data.iterrows():
            x, y = self.parent.latlon_to_pixel(row['latitude'], row['longitude'])
            x += self.map_offset_x  # Apply parallax
            y += self.map_offset_y
            risk = self.parent.calculate_danger_score(row)
            
            # Create radial gradient for each heatmap point
            gradient = QRadialGradient(x, y, 40)
            if risk < 4:
                gradient.setColorAt(0, QColor(0, 190, 255, 130))
                gradient.setColorAt(1, QColor(0, 100, 255, 0))
            elif risk < 7:
                gradient.setColorAt(0, QColor(255, 170, 0, 130))
                gradient.setColorAt(1, QColor(255, 120, 0, 0))
            else:
                gradient.setColorAt(0, QColor(255, 30, 30, 150))
                gradient.setColorAt(1, QColor(200, 0, 0, 0))
                
            painter.setBrush(QBrush(gradient))
            painter.setPen(Qt.GlobalColor.transparent)
            painter.drawEllipse(int(x)-40, int(y)-40, 80, 80)
        
        # Draw city dots with glowing effect
        for _, row in self.data.iterrows():
            x, y = self.parent.latlon_to_pixel(row['latitude'], row['longitude'])
            x += self.map_offset_x  # Apply parallax
            y += self.map_offset_y
            risk = self.parent.calculate_danger_score(row)
            
            # Outer glow
            outer_color = QColor(0, 200, 0, 100) if risk < 4 else QColor(255, 165, 0, 100) if risk < 7 else QColor(200, 0, 0, 100)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(outer_color, 2))
            painter.drawEllipse(int(x)-10, int(y)-10, 20, 20)
            
            # Inner dot
            inner_color = QColor(0, 220, 0) if risk < 4 else QColor(255, 165, 0) if risk < 7 else QColor(220, 0, 0)
            painter.setBrush(QBrush(inner_color, Qt.BrushStyle.SolidPattern))
            painter.setPen(Qt.GlobalColor.transparent)
            painter.drawEllipse(int(x)-6, int(y)-6, 12, 12)
        
        painter.end()



    def mousePressEvent(self, event: QMouseEvent):
        x = event.position().x()
        y = event.position().y()
        lat, lon = self.parent.pixel_to_latlon(x, y)
        nearest, dist = self.parent.find_nearest_location(lat, lon)
        if nearest is not None:
            self.parent.display_location_info(nearest)
        else:
            QMessageBox.information(self, "No Data", "No crime data for this location.")

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Women's Safety AI App - Global Edition")
        self.setMinimumSize(1200, 850)
        
        # Professional UI style
        self.setStyleSheet("""
            QWidget {
                background-color: #f5f8fa;
                color: #333;
                font-family: 'Segoe UI', 'Arial', sans-serif;
            }
            QPushButton {
                background-color: #2e86de;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1c6dc9;
            }
            QTabWidget::pane {
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: white;
            }
            QTabBar::tab {
                background-color: #e6e6e6;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: white;
                border: 1px solid #ddd;
                border-bottom: 1px solid white;
            }
            QComboBox {
                border: 1px solid #ddd;
                border-radius: 4px;
                padding: 4px 8px;
                background-color: white;
            }
            QTextEdit, QListWidget {
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: white;
            }
            QGroupBox {
                border: 1px solid #ddd;
                border-radius: 4px;
                margin-top: 1em;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 0 3px;
                background-color: #f5f8fa;
            }
        """)

        # Initialize last score factors dictionary
        self.last_score_factors = {
            'base_crime_score': 0.0,
            'context_score': 0.0,
            'context_factors': {}
        }
        
        # Load international data
        try:
            self.intl_data = pd.read_csv('international_data.csv')
        except Exception as e:
            print(f"Warning: Could not load international data: {e}")
            self.intl_data = pd.DataFrame()
            
        # Load detailed crime data
        try:
            self.data = pd.read_csv('sample_crime_data.csv')
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load crime data: {e}")
            sys.exit(1)
            
        # Train AI model (RandomForest) for risk prediction
        self.model, self.scaler, self.label_encoders = self.train_ai_model()
        
        # Create main layout
        main_layout = QVBoxLayout(self)
        
        # Create header with title and search
        header_layout = QHBoxLayout()
        app_title = QLabel("Women's Safety AI")
        app_title.setStyleSheet("font-size: 24px; font-weight: bold; color: #2e86de;")
        
        # Search box for finding locations
        search_layout = QHBoxLayout()
        search_label = QLabel("Search Location:")
        self.city_search = QComboBox()
        self.city_search.setEditable(True)
        self.city_search.addItems(sorted(self.data['location'].astype(str)))
        self.city_search.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.city_search.setMinimumWidth(250)
        self.city_search.activated.connect(self.on_city_selected)
        search_layout.addWidget(search_label)
        search_layout.addWidget(self.city_search)
        
        header_layout.addWidget(app_title)
        header_layout.addStretch()
        header_layout.addLayout(search_layout)
        
        # Add header to main layout
        main_layout.addLayout(header_layout)
        
        # Create tab widget for organizing content
        self.tabs = QTabWidget()
        
        # Tab 1: Map & Safety Score
        self.tab_map = QWidget()
        self.tabs.addTab(self.tab_map, "Map & Safety Score")
        
        # Tab 2: Time-Based Analysis
        self.tab_time = QWidget()
        self.tabs.addTab(self.tab_time, "Time-Based Risk")
        
        # Tab 3: Legal Context
        self.tab_legal = QWidget()
        self.tabs.addTab(self.tab_legal, "Safety Equipment & Laws")
        
        # Tab 4: Emergency Contacts
        self.tab_emergency = QWidget()
        self.tabs.addTab(self.tab_emergency, "Emergency Information")
        
        # Add tabs to main layout
        main_layout.addWidget(self.tabs, 1)  # 1 = stretch factor
        
        # Setup Map & Safety tab
        self.setup_map_tab()
        
        # Setup Time Analysis tab
        self.setup_time_tab()
        
        # Setup Legal Context tab
        self.setup_legal_tab()
        
        # Setup Emergency tab
        self.setup_emergency_tab()

    def setup_map_tab(self):
        """Set up the Map & Safety Score tab"""
        # Layout for the tab
        map_layout = QHBoxLayout(self.tab_map)
        
        # Map frame on the left
        self.map_label = MapLabel(self, self.data)
        map_frame = QFrame()
        map_frame.setStyleSheet("background-color: white; border: 1px solid #ddd; border-radius: 4px;")
        map_frame_layout = QVBoxLayout(map_frame)
        map_frame_layout.addWidget(self.map_label)
        
        # Safety info panel on the right
        info_panel = QFrame()
        info_panel.setStyleSheet("background-color: white; border: 1px solid #ddd; border-radius: 4px;")
        info_panel.setMinimumWidth(350)
        info_panel.setMaximumWidth(400)
        info_layout = QVBoxLayout(info_panel)
        
        # Safety information panel
        info_label = QLabel("Location Safety Information")
        info_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        
        self.info_panel = QTextEdit()
        self.info_panel.setReadOnly(True)
        self.info_panel.setMinimumHeight(300)
        self.info_panel.setText('Select a location on the map to view safety information.')
        
        # Safety items list
        items_label = QLabel("Recommended Safety Items")
        items_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        
        self.safety_items_list = QListWidget()
        
        # Add report button
        self.report_frame = QFrame()
        report_layout = QVBoxLayout(self.report_frame)
        report_title = QLabel("Submit Safety Report")
        report_title.setStyleSheet("font-weight: bold;")
        
        self.report_input = QLineEdit()
        self.report_input.setPlaceholderText("Describe a safety issue or tip...")
        
        self.report_button = QPushButton("Submit Report")
        self.report_button.clicked.connect(self.on_report_clicked)
        
        report_layout.addWidget(report_title)
        report_layout.addWidget(self.report_input)
        report_layout.addWidget(self.report_button)
        
        # Add all widgets to the info panel
        info_layout.addWidget(info_label)
        info_layout.addWidget(self.info_panel)
        info_layout.addWidget(items_label)
        info_layout.addWidget(self.safety_items_list)
        info_layout.addWidget(self.report_frame)
        info_layout.addStretch()
        
        # Add both frames to the map layout
        map_layout.addWidget(map_frame, 7)  # 70% width
        map_layout.addWidget(info_panel, 3)  # 30% width
        
    def setup_time_tab(self):
        """Set up the Time-Based Risk Analysis tab"""
        # Layout for the tab
        time_layout = QVBoxLayout(self.tab_time)
        
        # Add time selection controls
        controls_frame = QFrame()
        controls_frame.setStyleSheet("background-color: white; border: 1px solid #ddd; border-radius: 4px; padding: 10px;")
        controls_layout = QHBoxLayout(controls_frame)
        
        # Time selection
        time_group = QGroupBox("Select Time of Day")
        time_group_layout = QHBoxLayout(time_group)
        
        self.time_selector = QTimeEdit()
        self.time_selector.setDisplayFormat("HH:mm")
        self.time_selector.setTime(QTime.currentTime())
        
        update_time_btn = QPushButton("Update Risk Analysis")
        update_time_btn.clicked.connect(self.update_time_risk)
        
        time_group_layout.addWidget(self.time_selector)
        time_group_layout.addWidget(update_time_btn)
        
        # Location for time analysis
        location_group = QGroupBox("Location")
        location_layout = QHBoxLayout(location_group)
        
        location_label = QLabel("Analyzing: ")
        self.time_location_label = QLabel("No location selected")
        self.time_location_label.setStyleSheet("font-weight: bold;")
        
        location_layout.addWidget(location_label)
        location_layout.addWidget(self.time_location_label)
        location_layout.addStretch()
        
        # Add groups to controls layout
        controls_layout.addWidget(time_group)
        controls_layout.addWidget(location_group)
        
        # Create graph widget for time-based risk
        self.time_graph = TimeRiskGraph()
        self.time_graph.setMinimumHeight(400)
        
        # Add widgets to time layout
        time_layout.addWidget(controls_frame)
        time_layout.addWidget(self.time_graph)
        
    def setup_legal_tab(self):
        """Set up the Legal Context tab"""
        # Layout for the tab
        legal_layout = QVBoxLayout(self.tab_legal)
        
        # Create legal context display
        self.legal_display = LegalContextDisplay()
        
        # Add widget to legal layout
        legal_layout.addWidget(self.legal_display)
        
    def setup_emergency_tab(self):
        """Set up the Emergency Information tab"""
        # Layout for the tab
        emergency_layout = QVBoxLayout(self.tab_emergency)
        
        # Create emergency contact display
        self.emergency_display = EmergencyContactDisplay()
        
        # Add widget to emergency layout
        emergency_layout.addWidget(self.emergency_display)
        
    def on_city_selected(self, idx):
        city = self.city_search.currentText()
        row = self.data[self.data['location'] == city].iloc[0]
        self.display_location_info(row)

    def on_report_clicked(self):
        text = self.report_input.text().strip()
        if not text:
            QMessageBox.warning(self, "Empty Report", "Please enter a safety report or tip before submitting.")
            return
            
        city = self.city_search.currentText()
        QMessageBox.information(self, "Report Submitted", "Thank you for your report! It will help others stay safe.")
        self.report_input.clear()
    
    def update_time_risk(self):
        """Update time-based risk analysis based on selected time"""
        # Get current location
        current_location = self.time_location_label.text()
        if current_location == "No location selected":
            QMessageBox.information(self, "No Location", "Please select a location on the map first.")
            return
            
        # Find location data
        location_data = self.data[self.data['location'] == current_location]
        if not location_data.empty:
            # Update the graph with the location data
            self.time_graph.update_data(location_data.iloc[0])
            
            # Calculate risk at specific time
            selected_time = self.time_selector.time()
            risk_at_time = self.calculate_danger_score(location_data.iloc[0], selected_time)
            
            # Display risk at specific time
            if risk_at_time < 3.5:
                risk_level = "LOW RISK"
                color = "green"
            elif risk_at_time < 7:
                risk_level = "MEDIUM RISK"
                color = "orange"
            else:
                risk_level = "HIGH RISK"
                color = "red"
                
            QMessageBox.information(self, "Time-Based Risk", 
                                 f"Risk level at {selected_time.toString('hh:mm')} is: \n\n" +
                                 f"<span style='font-size:16pt; font-weight:bold; color:{color};'>{risk_at_time:.1f}/10</span>\n" +
                                 f"<span style='font-weight:bold; color:{color};'>({risk_level})</span>")


    def simulate_alerts(self):
        # Simulated live alerts
        import random
        alerts = [
            "Police advisory: Avoid isolated areas after 9pm.",
            "Recent incident: Theft reported near railway station.",
            "Festival crowd advisory: Stay alert in public gatherings.",
            "Safe zone: Police patrolling increased in city center.",
            "Weather alert: Heavy rain, avoid poorly lit streets."
        ]
        for i in range(3):
            self.alerts_panel.addItem(random.choice(alerts))

    def latlon_to_pixel(self, lat, lon):
        # Inverse of pixel_to_latlon, for plotting overlays
        lat_max, lat_min = 37.0, 6.0
        lon_min, lon_max = 68.0, 97.0
        y = 700 * (lat_max - lat) / (lat_max - lat_min)
        x = 700 * (lon - lon_min) / (lon_max - lon_min)
        return x, y

    def pixel_to_latlon(self, x, y):
        lat_max, lat_min = 37.0, 6.0
        lon_min, lon_max = 68.0, 97.0
        lat = lat_max - (y / 700) * (lat_max - lat_min)
        lon = lon_min + (x / 700) * (lon_max - lon_min)
        return lat, lon

    def find_nearest_location(self, lat, lon):
        if self.data.empty:
            return None, None
        min_dist = float('inf')
        nearest = None
        for _, row in self.data.iterrows():
            d = haversine(lat, lon, row['latitude'], row['longitude'])
            if d < min_dist:
                min_dist = d
                nearest = row
        return nearest, min_dist

    def train_ai_model(self):
        # Prepare features and target for risk prediction
        df = self.data.copy()
        if df.empty:
            return None, None, None
        features = ['assault','rape','harassment','population_density','lit_rate','gender_ratio','police_density','cctv_coverage','user_reports']
        cat_features = ['lighting','time_of_day_risk','festival_risk','urban_rural']
        X = df[features+cat_features].copy()
        # Encode categorical
        label_encoders = {}
        for col in cat_features:
            le = LabelEncoder()
            X[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
        # Target: high risk (score > 6.5)
        y = (df['assault'] + 2*df['rape'] + df['harassment']) > (0.65 * (df['assault'].max() + 2*df['rape'].max() + df['harassment'].max()))
        y = y.astype(int)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = RandomForestClassifier(n_estimators=80, random_state=42)
        model.fit(X_scaled, y)
        return model, scaler, label_encoders

    def display_location_info(self, row):
        # Calculate danger score
        danger_score = self.calculate_danger_score(row)
        
        # Get color based on danger score
        if danger_score < 3.5:
            score_color = "#27ae60"  # Green (safe)
            risk_level = "LOW RISK"
        elif danger_score < 7:
            score_color = "#f39c12"  # Orange (medium risk)
            risk_level = "MEDIUM RISK"
        else:
            score_color = "#c0392b"  # Red (high risk)
            risk_level = "HIGH RISK"
            
        # Get AI prediction for risk
        risk_pred, risk_prob = self.predict_risk(row)
        
        # Main location header with prominent danger score
        info = f"""
        <div style='text-align:center; margin-bottom:15px;'>
            <h2 style='margin:0'>{row['location']}</h2>
            <div style='font-size:28px; font-weight:bold; color:{score_color};'>
                {danger_score:.1f}/10
            </div>
            <div style='font-weight:bold; color:{score_color};'>
                {risk_level}
            </div>
        </div>
        
        <div style='margin-top:10px; font-weight:bold;'>CRIME STATISTICS:</div>
        <table style='width:100%; margin-bottom:10px;'>
            <tr>
                <td><span style='color:#c0392b;'>Assault:</span></td>
                <td align='right'>{row['assault']}</td>
            </tr>
            <tr>
                <td><span style='color:#c0392b;'>Rape:</span></td>
                <td align='right'>{row['rape']}</td>
            </tr>
            <tr>
                <td><span style='color:#c0392b;'>Harassment:</span></td>
                <td align='right'>{row['harassment']}</td>
            </tr>
        </table>
        
        <div style='margin-top:10px; font-weight:bold;'>RISK FACTORS:</div>
        <table style='width:100%; margin-bottom:10px;'>
            <tr>
                <td>Population Density:</td>
                <td align='right'>{row['population_density']} per km²</td>
            </tr>
            <tr>
                <td>Police Presence:</td>
                <td align='right'>{row['police_density']} stations/100k</td>
            </tr>
            <tr>
                <td>CCTV Coverage:</td>
                <td align='right'>{row['cctv_coverage']}%</td>
            </tr>
            <tr>
                <td>Lighting Conditions:</td>
                <td align='right'>{row['lighting']}</td>
            </tr>
            <tr>
                <td>Time Risk Factor:</td>
                <td align='right'>{row['time_of_day_risk']}</td>
            </tr>
            <tr>
                <td>Urban/Rural:</td>
                <td align='right'>{row['urban_rural']}</td>
            </tr>
            <tr>
                <td>Crowd/Festival Risk:</td>
                <td align='right'>{row['festival_risk']}</td>
            </tr>
        </table>
        
        <div style='margin-top:10px; font-weight:bold;'>AI RISK BREAKDOWN:</div>
        <div>
            <div>Base Crime Risk: {self.last_score_factors['base_crime_score']:.1f}/10 (Based on crime statistics)</div>
            <div>Contextual Risk: +{self.last_score_factors['context_score']:.1f} (Based on environmental factors)</div>
            <div style='margin-top:5px; font-style:italic;'>Machine learning confidence: {risk_prob*100:.0f}%</div>
        </div>
        
        <div style='margin-top:15px; font-weight:bold;'>SAFETY RECOMMENDATIONS:</div>
        <div>{self.get_safety_tips(row)}</div>
        """
        
        self.info_panel.setHtml(info)
        
        # Show recommended safety items
        self.safety_items_list.clear()
        for item in self.get_safety_items(row):
            list_item = QListWidgetItem(item)
            self.safety_items_list.addItem(list_item)
        
        # Update time analysis tab with this location
        self.time_location_label.setText(row['location'])
        self.time_graph.update_data(row)
        
        # Update legal tab for the country (assuming India for the sample data)
        # In a real app, this would use actual country data from the location
        country = "India"  # For this demo, we'll assume all locations are in India
        
        # Update the country combo box in legal display
        index = self.legal_display.country_combo.findText(country)
        if index >= 0:
            self.legal_display.country_combo.setCurrentIndex(index)
            
        # Update emergency info for this country
        if country in self.intl_data['country'].values:
            country_data = self.intl_data[self.intl_data['country'] == country].iloc[0]
            emergency_number = country_data['emergency_number']
            self.emergency_display.update_for_country(country, emergency_number)

    def predict_risk(self, row):
        if self.model is None:
            return (False, 0.0)
        features = ['assault','rape','harassment','population_density','lit_rate','gender_ratio','police_density','cctv_coverage','user_reports']
        cat_features = ['lighting','time_of_day_risk','festival_risk','urban_rural']
        X = pd.DataFrame([{f: row[f] for f in features + cat_features}])
        for col in cat_features:
            le = self.label_encoders[col]
            X[col] = le.transform([row[col]])
        X_scaled = self.scaler.transform(X)
        prob = self.model.predict_proba(X_scaled)[0][1]
        pred = self.model.predict(X_scaled)[0]
        return pred, prob

    def calculate_danger_score(self, row, time_of_day=None):
        """
        Calculate danger score on a scale of 0-10 (10 being most dangerous)
        Heavily weighted toward harassment, rape, and assault data
        Additional factors modify the base risk score
        """
        # Base risk calculation (focused on violent crimes against women)
        max_assault = self.data['assault'].max()
        max_rape = self.data['rape'].max()
        max_harassment = self.data['harassment'].max()
        
        # Primary weighting focused on women's safety crimes (70% of base score)
        score = (
            0.35 * (row['assault'] / max_assault) +  # 35% weight on assault
            0.25 * (row['rape'] / max_rape) +          # 25% weight on rape 
            0.10 * (row['harassment'] / max_harassment)  # 10% weight on harassment
        ) * 10
        
        # Calculate contribution from contextual factors
        # These factors explain the remaining 30% of risk score
        context_score = 0
        context_factors = {}
        
        # Calculate population density effect (crowded areas may have more harassment)
        max_density = self.data['population_density'].max()
        density_factor = (row['population_density'] / max_density) * 0.5
        context_score += density_factor
        context_factors['population_density'] = density_factor
        
        # Calculate police presence effect (inverted - more police = safer)
        max_police = self.data['police_density'].max() 
        police_factor = (1 - (row['police_density'] / max_police)) * 0.7 if max_police else 0
        context_score += police_factor
        context_factors['lack_of_police'] = police_factor
        
        # Calculate CCTV coverage effect (inverted - more cameras = safer)
        max_cctv = self.data['cctv_coverage'].max()
        cctv_factor = (1 - (row['cctv_coverage'] / max_cctv)) * 0.4 if max_cctv else 0
        context_score += cctv_factor
        context_factors['lack_of_surveillance'] = cctv_factor
        
        # Time-based risk factor (late night is more dangerous)
        time_factor = 0
        if time_of_day:
            # User provided specific time
            hour = time_of_day.hour()
            if 22 <= hour or hour <= 4:  # 10pm - 4am highest risk
                time_factor = 1.0
            elif 4 < hour <= 6:  # 4am-6am high risk 
                time_factor = 0.8
            elif 18 <= hour < 22:  # 6pm-10pm moderate risk
                time_factor = 0.5
            else:  # daytime lower risk
                time_factor = 0.2
        else: 
            # Use data from location
            if str(row['time_of_day_risk']).strip().lower() == 'high':
                time_factor = 1.0
            elif str(row['time_of_day_risk']).strip().lower() == 'med':
                time_factor = 0.5
            else:
                time_factor = 0.2
                
        context_score += time_factor
        context_factors['time_of_day'] = time_factor
        
        # Lighting conditions (poor lighting increases risk)
        lighting_factor = 0
        if str(row['lighting']).strip().lower() == 'poor':
            lighting_factor = 0.8
        elif str(row['lighting']).strip().lower() == 'avg':
            lighting_factor = 0.4
        else:
            lighting_factor = 0.1
            
        context_score += lighting_factor
        context_factors['lighting_conditions'] = lighting_factor
        
        # Festival/crowd factor (events can increase risk of harassment)
        crowd_factor = 0
        if str(row['festival_risk']).strip().lower() == 'high':
            crowd_factor = 0.7
        elif str(row['festival_risk']).strip().lower() == 'med':
            crowd_factor = 0.4
        else:
            crowd_factor = 0.1
            
        context_score += crowd_factor
        context_factors['crowd_festival'] = crowd_factor
        
        # Urban/rural factor (isolated areas can be higher risk)
        location_factor = 0.3 if str(row['urban_rural']).strip().lower() == 'rural' else 0.1
        context_score += location_factor
        context_factors['location_isolation'] = location_factor
        
        # User reports factor (more reports = higher risk)
        max_reports = self.data['user_reports'].max()
        report_factor = (row['user_reports'] / max_reports) * 0.6 if max_reports else 0
        context_score += report_factor
        context_factors['community_reports'] = report_factor
        
        # Add weighted context score (max 3 points from context)
        context_score = min(context_score, 3.0)
        final_score = score + context_score
        
        # Store context factors for detailed breakdown display
        self.last_score_factors = {
            'base_crime_score': score,
            'context_score': context_score,
            'context_factors': context_factors
        }
        
        # Return final score (capped at 10)
        return min(final_score, 10.0)

    def get_safety_tips(self, row):
        tips = []
        # Context-aware tips
        if row['lighting'] == 'poor':
            tips.append('Carry a flashlight or use your phone light.')
        if row['cctv_coverage'] < 30:
            tips.append('Stay in well-monitored areas.')
        if row['police_density'] < 1:
            tips.append('Keep emergency contacts handy.')
        if row['urban_rural'] == 'rural':
            tips.append('Prefer traveling in groups in rural areas.')
        if row['time_of_day_risk'] == 'high':
            tips.append('Avoid late night travel.')
        if row['festival_risk'] == 'high':
            tips.append('Be extra cautious during festivals/events.')
        if row['harassment'] > 1000:
            tips.append('Carry pepper spray or personal alarm.')
        if row['rape'] > 200:
            tips.append('Travel in groups or use trusted transport.')
        if row['user_reports'] > 5:
            tips.append('Check recent user safety reports for this area.')
        if not tips:
            tips.append('Area generally safe. Remain vigilant.')
        return '<br>'.join(tips)

    def get_safety_items(self, row):
        # Recommend safety items based on context
        items = []
        if row['lighting'] == 'poor':
            items.append('🔦 Flashlight')
        if row['harassment'] > 1000 or row['time_of_day_risk'] == 'high':
            items.append('🧴 Pepper Spray')
        if row['urban_rural'] == 'rural' or row['police_density'] < 1:
            items.append('📢 Personal Alarm')
        if row['cctv_coverage'] < 30:
            items.append('📱 Phone with Emergency App')
        if row['festival_risk'] == 'high':
            items.append('🎫 ID/Travel Document')
        if not items:
            items.append('🟢 Stay vigilant and aware')
        return items


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
