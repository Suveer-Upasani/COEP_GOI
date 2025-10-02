import matplotlib.pyplot as plt
from textwrap import wrap

# Data
technologies = [
    "MediaPipe Pose",
    "OpenCV (cv2)",
    "Python",
    "NumPy / SciPy",
    "Flask",
    "Matplotlib / Seaborn",
    "Pandas",
    "HTML/CSS/JavaScript"
]

purposes = [
    "Core pose estimation: precisely tracks 33 body landmarks in real-time to analyze joint angles and positions.",
    "Video stream processing: handles camera input, frame manipulation, and overlay of visual feedback (skeletons, trajectories, UI).",
    "Backend logic: orchestrates the entire system flow, from data processing and analysis to application control.",
    "Scientific computing: performs all mathematical calculations, statistical analysis, signal filtering, and peak detection for rep counting.",
    "Web framework: serves the web application, manages API routes for system control, and streams video to the frontend.",
    "Data visualization: generates all analytical plots and charts (scores over time, radar charts, trajectory maps) for post-session review.",
    "Data handling: structures and manages time-series data from reps and sessions for efficient analysis and visualization.",
    "Frontend interface: creates the user-facing dashboard for competition management, live feedback, and leaderboard display."
]

# Wrap text for better visibility
wrapped_purposes = ["\n".join(wrap(text, 50)) for text in purposes]

# Create figure
fig, ax = plt.subplots(figsize=(16, 9))  # Poster-friendly size
ax.axis('tight')
ax.axis('off')

# Table data
table_data = list(zip(technologies, wrapped_purposes))

# Create table
table = ax.table(cellText=table_data, colLabels=["Technology", "Implementation Purpose"], 
                 cellLoc='left', colLoc='center', loc='center')

# Styling
table.auto_set_font_size(False)
table.set_fontsize(14)  # Larger font for poster
table.auto_set_column_width([0, 1])

# Blue header and black-and-white content
header_color = "#1f77b4"  # Matplotlib default blue
for key, cell in table.get_celld().items():
    cell.set_edgecolor("black")
    if key[0] == 0:  # Header
        cell.set_facecolor(header_color)
        cell.get_text().set_color("white")
        cell.set_fontsize(16)
        cell.set_height(0.1)
    else:
        cell.set_facecolor("white")
        cell.get_text().set_color("black")
        cell.set_height(0.12)  # Make cells taller for readability

# Save as high-res image for poster
plt.savefig("tech_stack_poster_blue.png", dpi=300, bbox_inches='tight')

plt.show()
