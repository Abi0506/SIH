# SIH

# Usage of Watch Data

The proliferation of wearable devices has enabled continuous, real-time health monitoring outside clinical settings. Modern smartwatches and fitness trackers are equipped with sensors capable of measuring heart rate (HR), heart rate variability (HRV), blood oxygen saturation (SpO₂), activity levels, sleep patterns, and, in some cases, electrocardiogram (ECG) signals. These health signals, when collected and analyzed systematically, can be leveraged to detect anomalies indicative of potential medical or physiological risks. This project focuses on building an AI-based health anomaly detection system using smartwatch data, while ensuring data privacy, personalization, and practical feasibility.

## Data Acquisition

Data acquisition is achieved through official platform APIs and SDKs:

- For Android devices and non-Apple wearables:
    - Google Fit API
    - Samsung Health SDK
- For Apple devices:
    - HealthKit

Users provide explicit consent to allow the application to read specific health metrics. Upon authorization, the mobile application can retrieve both historical and real-time data. Health data is typically time-stamped and delivered in structured formats such as JSON or SDK objects. 

Typical sampling rates:
- Heart rate: 1 second to 1 minute
- SpO₂ and other physiological metrics: Lower frequencies (device-dependent)

Collected data undergoes preprocessing to ensure quality and consistency. Noise and artifacts in heart rate or SpO₂ measurements are filtered using median or low-pass filters. Missing or low-quality samples are imputed or flagged, and data is resampled to consistent time intervals to facilitate analysis. Derived features, such as rolling mean, standard deviation, slope of heart rate, and time-of-day baselines, are computed over defined windows to capture the user’s normal physiological patterns. Personalization is critical, as baseline health metrics vary significantly between individuals. A calibration period of 7–14 days is used to establish each user’s typical ranges for heart rate, HRV, SpO₂, and activity levels.

Anomaly detection is implemented using a hybrid AI approach. Isolation Forest models provide unsupervised detection by identifying points that deviate significantly from established baseline patterns. LSTM autoencoders capture temporal dependencies in sequential health data, allowing the system to detect abnormal trends in heart rate or SpO₂ over time. Rule-based overlays are applied to critical physiological thresholds, ensuring that extreme events such as sustained low oxygen saturation or rapid heart rate spikes trigger immediate alerts. Anomaly scores from multiple signals are fused using weighted aggregation to produce a final health risk indicator.

Data security and privacy are prioritized. All health data is transmitted via encrypted channels and stored securely. Users maintain full control over their data and may revoke access at any time. The system design supports real-time monitoring on the device for rapid alerts, as well as cloud-based processing for heavier AI models and long-term analysis.

In conclusion, this AI-driven smartwatch health monitoring system demonstrates the feasibility of continuous, personalized anomaly detection. By leveraging modern wearable sensor data and advanced machine learning models, the system can identify deviations from normal physiological patterns, enabling proactive interventions and enhancing user safety in daily life.

---

# Smart Safety Score Prediction

for ai scoring and trip plan  Problem Overview

The goal of an AI-based tourist safety scoring and itinerary recommendation system is to help travelers make safer choices while planning trips, by computing a safety score for their planned itinerary and suggesting modifications that reduce risk. This system combines multiple AI techniques: supervised learning for risk scoring, explainable AI for transparency, and recommendation systems for safer itinerary planning.

At a high level, the system integrates:

User inputs: traveler profile, trip preferences, planned itinerary.

Data sources: geospatial data, crime statistics, environmental hazards, historical incident reports, weather data, crowd density, connectivity data.

Processing pipelines: feature extraction, risk scoring, itinerary optimization.

User-facing outputs: a safety score, risk alerts, and a recommended safer itinerary.

## 2. Dataset Creation

A robust AI model requires a rich, multi-dimensional dataset covering both traveler characteristics and environmental risk factors. The datasets can be divided into the following categories:

### 2.1 User Profile Data

Attributes: age, gender, group size, nationality, travel style (adventurous, cultural, family-friendly).

Purpose: These features are used to personalize risk scores because risk tolerance differs by traveler type. For example, solo female travelers may have higher risk sensitivity in certain regions.

### 2.2 Itinerary Data

Attributes: list of locations, types of activities, planned dates, expected travel times.

Purpose: These are mapped to risk factors, such as dangerous activities (trekking, rafting), travel during night hours, or visiting high-crime zones.

### 2.3 Environmental and Location Risk Data

Geospatial Data: OpenStreetMap, GIS datasets, Mapbox tiles.

Crime Data: local police reports, historical tourist incident databases.

Weather Data: APIs for temperature extremes, storms, rainfall, or flood warnings.

Terrain Data: slope, forest density, elevation changes (for adventure areas).

Remote Connectivity Data: cellular network coverage maps, WiFi availability.

Crowd Density: public events, tourist site popularity over time.

Integration: These datasets are combined to compute a per-location risk metric.

### 2.4 Activity Risk Data

Each planned activity is scored based on historical incident frequency.

Example: rafting in river X might have a risk score of 0.7, while visiting a museum is 0.1.

This data can be gathered from tourism boards, historical accident reports, or IoT sensor logs (from smart bands or wearables).

### 2.5 Data Labeling

Supervised Learning Requirement: For training ML models, historical data must be labeled with outcomes: incidents, near-misses, or safe trips.

Labels can be binary (safe/unsafe) or continuous (0–100 risk score).

Synthetic augmentation may be used for rare events, simulating unsafe scenarios with realistic environmental parameters.

## 3. Feature Engineering

Once datasets are collected, they are preprocessed to generate meaningful features for ML models.

Numerical Features: travel distance between locations, number of high-risk activities, duration of night travel.

Categorical Features: traveler type (solo female, family, adventure), activity type, region type (urban, forest, mountainous).

Temporal Features: time of day, season, expected crowd density.

Geospatial Features: encoded using latitude/longitude, polygon intersections with restricted zones, proximity to emergency services.

Composite Risk Features: weighted combination of location risk, activity risk, and traveler context, normalized to a 0–1 scale.

For explainable AI, features should be interpretable so that SHAP or LIME analysis can quantify each feature’s contribution to the final safety score.

## 4. AI-Based Risk Scoring Engine

The risk scoring engine is the heart of the system. It evaluates the likelihood of incidents occurring based on user itinerary and profile.

### 4.1 Model Selection

Gradient Boosting Models (XGBoost / LightGBM): effective for tabular data, capturing non-linear feature interactions.

Random Forests: robust to overfitting, provide feature importance metrics.

Neural Networks: can be used for more complex interactions, especially if we integrate sequential travel data (RNNs for day-to-day itinerary risk prediction).

### 4.2 Model Training

Input: engineered features (user profile, itinerary, environmental risks).

Output: safety score, e.g., 0–100.

Loss Function: for regression, mean squared error; for classification (safe/unsafe), binary cross-entropy.

Validation: cross-validation over regions, seasons, and traveler types to avoid geographic or demographic bias.

### 4.3 Explainable AI

SHAP Values: quantify how each feature (e.g., night travel in forest, solo female traveler) contributes to the final risk score.

Benefit: allows authorities and users to understand why a trip is considered risky and improves trust in the system.

## 5. Safer Itinerary Recommendation Engine

Once the safety score is calculated, a recommendation engine optimizes the user’s itinerary for improved safety.

### 5.1 Graph-Based Optimization

Locations are treated as nodes; travel paths as edges with risk weights.

Objective: minimize cumulative risk score while maintaining travel preferences and constraints.

Algorithm: Dijkstra or A* search on risk-weighted graphs, or dynamic programming for multi-stop trips.

### 5.2 Content-Based Recommender

Suggests alternative sites/activities with similar experience but lower risk.

Example: If rafting is high-risk, suggest kayaking on a safer river.

Personalized based on travel style and profile.

### 5.3 Personalization Layer

Aligns recommendations with traveler preferences: cultural, adventure, family-friendly.

Ensures suggestions respect the user’s original intent while enhancing safety.

## 6. User Workflow

The user workflow is designed for simplicity, speed, and safety awareness:

**Input Stage:**

User provides profile, travel preferences, and planned itinerary via the app or web portal.

Optional real-time tracking or wearable data integration.

**Processing Stage:**

System fetches environmental, crime, and activity risk datasets.

Feature extraction converts raw data into a structured input for AI models.

**Risk Evaluation:**

ML model computes the safety score for the itinerary.

Explainable AI provides a breakdown of high-risk factors.

**Recommendation Stage:**

Graph optimization and recommender engine suggest modifications to reduce risk.

Alternative routes or activities are presented, respecting the traveler’s style.

**Output Stage:**

User sees:

- Safety Score before & after optimization.
- Highlighted risks (e.g., “Night travel through forested area”).
- Suggested safer itinerary (alternative sites and activities).
- Optional alerts for restricted zones, connectivity gaps, or weather warnings.

**Continuous Feedback Loop:**

User modifications and real-time monitoring updates models.

Feedback is stored in the database to improve future risk predictions (reinforcement learning or online learning can be incorporated).

## 7. System Deployment & Security

### 7.1 Security

Blockchain-based tourist ID ensures tamper-proof KYC and itinerary logs.

End-to-end encryption protects user data during transmission.

Spatial databases (PostgreSQL + PostGIS) store geospatial risk and itinerary data efficiently.

### 7.2 Real-Time Integration

APIs serve risk scores and recommendations to mobile/web apps.

Optional integration with emergency services for real-time alerts.

## 8. Technical Challenges & Considerations

Data Sparsity: Rare incidents make supervised learning challenging; can be mitigated with data augmentation or simulation.

Model Generalization: Ensure models perform across regions, seasons, and traveler types.

Explainability: High-stakes recommendations require transparency to ensure user trust.

Scalability: Real-time recommendation for many users requires efficient data pipelines and model inference optimization.

Privacy Compliance: GDPR, Indian IT Rules compliance for sensitive personal and location data.

## Conclusion

Technically, the system combines AI, geospatial analysis, and recommendation algorithms to create a personalized, safe travel experience. AI risk scoring evaluates every trip element, while explainable models clarify risk contributions. The recommendation engine optimizes itineraries, providing travelers with safer alternatives without compromising preferences. This framework relies heavily on robust datasets, feature engineering, and graph optimization, all presented through a secure and user-friendly interface.

---

# anomaly ai detection

for anomaly ai detection AI-Based Anomaly Detection for Tourist Safety

Tourism in remote and challenging regions, such as Northeast India, involves exposure to unpredictable terrains, adverse weather, and environmental hazards. Tourists, especially trekkers, often face risks like getting lost, health emergencies, or inadvertent entry into hazardous zones. While conventional safety mechanisms rely on manual monitoring, fixed GPS tracking, or rule-based geofencing, these approaches are reactive and often fail to detect subtle deviations or emerging risks in real-time. To address this gap, we propose an AI-based anomaly detection system that continuously monitors tourist movement, environment, and health to proactively detect unusual or potentially dangerous situations. The system integrates multiple data sources, leverages advanced machine learning algorithms, and provides real-time alerts to users and authorities.

## 1. Data Collection and Sources

The foundation of anomaly detection lies in comprehensive, high-quality data from multiple modalities:

- **GPS and Movement Data:** Tourists’ location trajectories are collected from mobile devices and wearables. This includes latitude, longitude, altitude, speed, and heading at frequent intervals. Public datasets such as Microsoft Geolife, OpenStreetMap (OSM) routes, and prior trekking logs are used to establish baseline movement patterns.

- **Environmental and Hazard Data:** Data from government portals, satellite imagery, and agencies like NASA, Indian Meteorological Department (IMD), and EM-DAT are used to identify hazards like floods, landslides, wildlife-prone areas, or restricted zones.

- **Crime and Safety Data:** Historical crime reports from NCRB, police portals, and curated datasets on incidents in tourist areas help identify high-risk regions for route deviation analysis.

- **Health Data from Wearables:** Real-time vitals such as heart rate, body temperature, SpO2, and step counts are collected from users’ smartwatches. This allows early detection of physical distress or abnormal activity.

- **Synthetic Data for Rare Events:** To augment model robustness, synthetic anomalies are generated, including simulated route deviations, sudden stops in unsafe areas, or unusual health vitals patterns.

These diverse sources are ingested into a centralized data pipeline capable of handling streaming and batch data.

## 2. Data Pipeline and Storage

Collected raw data undergoes extraction, transformation, and loading (ETL) using Python-based tools like Pandas and Dask. GPS coordinates are cleaned for missing values or noise; health vitals are standardized to account for device variability.

Storage infrastructure includes:

- **PostgreSQL:** Stores structured logs of location, movement, and time-series data.
- **MongoDB:** Manages semi-structured data such as incident reports or environmental annotations.
- **Redis:** Handles real-time session data for immediate anomaly scoring and alerting.

This architecture ensures both historical trend analysis and real-time anomaly detection are possible.

## 3. Feature Engineering

Raw data is transformed into actionable features suitable for AI models:

- **Geospatial Features:** Using GeoPandas and OSMnx, location data is mapped against terrain, trails, and risk zones. Features include distance from route, deviation from group, and proximity to hazardous areas.
- **Temporal Features:** Time-series analysis identifies sudden stops, abnormal movement speed, or irregular path patterns.
- **Health Features:** Derived metrics include heart rate variability, abnormal step counts, and combined movement-vitals anomalies.
- **Contextual Features:** Risk overlays combine environmental, crime, and seasonal hazard data with user location to detect unsafe exposure.

Feature normalization, scaling, and anomaly scoring matrices are computed to feed into AI models.

## 4. AI/ML Model Training

The anomaly detection engine uses a hybrid approach combining supervised, semi-supervised, and unsupervised learning:

- **Sequence Models (LSTM/GRU):** Predict normal movement patterns using sequential GPS and health data. Deviations from predicted sequences are flagged as anomalies.

- **Isolation Forest and Local Outlier Factor (LOF):** Detect unusual patterns without labeled anomalies. These models identify outliers in multidimensional feature space, such as unusual speed combined with abnormal heart rate.

- **Autoencoders:** Unsupervised neural networks reconstruct normal patterns. High reconstruction errors indicate anomalies.

**Training Strategy:** Models are trained on historical data combined with synthetic anomalies. Cross-validation ensures robustness against overfitting. MLflow is used for versioning, experiment tracking, and model reproducibility.

## 5. Deployment and Real-Time Inference

To ensure timely detection, the system supports both edge and cloud inference:

- **Edge Deployment:** TensorFlow Lite or ONNX models run directly on mobile devices and wearables. This allows detection even in offline or low-network conditions.
- **Cloud Backend:** FastAPI / Node.js APIs provide real-time scoring, historical analysis, and dashboard integration. Containerized deployment using Docker and Kubernetes ensures scalability and fault tolerance.

Real-time anomaly scoring combines movement deviations, environmental risk, and health vitals to determine the probability of an incident.

## 6. Notification and Alerting

Upon detecting an anomaly above a defined threshold, the system triggers:

- **User Alerts:** Push notifications or SMS to warn tourists of potential risk.
- **Group Alerts:** Notifies other group members if a deviation or emergency is detected.
- **Control Room Notifications:** A React-based dashboard displays real-time alerts to authorities, including GPS location, risk type, and recommended response.

Alert thresholds are personalized based on user profile (e.g., age, fitness) to reduce false positives and alert fatigue.

## 7. Monitoring and Continuous Learning

The system continuously monitors incoming data, logging all events to ElasticSearch and visualizing via Kibana. Feedback loops enable:

- **Model Retraining:** Periodic updates to account for seasonal changes, new hazard zones, or updated crime data.
- **Threshold Tuning:** Adaptive thresholds reduce false negatives and false positives.
- **Performance Monitoring:** Logs track prediction accuracy, latency, and alert effectiveness.

## 8. Advantages of the System

- **Proactive Safety:** Detects anomalies before incidents escalate, reducing rescue response time.
- **Multi-Modal Integration:** Combines movement, environment, and health data for holistic monitoring.
- **Offline Capability:** Edge inference allows detection without continuous internet connectivity.
- **Scalable Architecture:** Cloud backend supports multiple tourists simultaneously, while containerization ensures portability.
- **Continuous Learning:** Retraining ensures adaptation to new routes, seasonal hazards, and user behaviors.

## 9. Conclusion

The AI-based anomaly detection system provides a robust, intelligent, and proactive safety net for tourists in remote regions. By integrating real-time GPS tracking, health data from smartwatches, environmental hazards, and historical crime patterns, the system identifies deviations and potential risks promptly. Its hybrid AI models (LSTM, Isolation Forest, Autoencoders) detect both known and unknown anomalies. Edge deployment ensures offline operation, while cloud infrastructure enables scalable monitoring and alerting. Alerts to users and authorities are immediate, actionable, and personalized. Continuous retraining ensures the system evolves with terrain changes, seasonal hazards, and new safety data.

This approach transforms tourist safety from reactive to predictive and preventive, significantly improving survival outcomes, reducing resource strain on authorities, and promoting confidence in adventure tourism in challenging regions.
