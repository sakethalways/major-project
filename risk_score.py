def calculate_risk_score(cluster, dataset_type='first'):
    if dataset_type == 'first':
        if cluster == 0:
            return "Low", "green", "Content"
        elif cluster == 1:
            return "Moderate", "orange", "Concerned"
        else:
            return "High", "red", "Anxious"
    else:  # Second dataset
        if cluster == 0:
            return "Low", "green", "Safe"
        elif cluster == 1:
            return "Moderate", "orange", "Neutral"
        else:
            return "High", "red", "Risky"

def generate_suggestions(risk_level):
    suggestions = {
        "Low": [
            "Set reasonable daily time limits for social media usage",
            "Take short breaks every hour to stretch and rest your eyes",
            "Engage in offline activities like reading or exercising",
            "Use app features to track your screen time",
            "Maintain a healthy balance between online and offline activities"
        ],
        "Moderate": [
            "Implement stricter time limits for social media and entertainment apps",
            "Take longer breaks away from screens, preferably outdoors",
            "Engage in more offline hobbies and social activities",
            "Use app blockers to limit access to distracting platforms during work/study hours",
            "Practice mindfulness techniques to be more present in your daily life",
            "Set up device-free zones or times in your home"
        ],
        "High": [
            "Significantly reduce your daily screen time, especially on social media",
            "Schedule regular 'digital detox' days where you avoid all non-essential screen use",
            "Seek professional help if you feel your online usage is affecting your mental health",
            "Use strict app blockers and consider removing certain apps from your devices",
            "Engage in more physical activities and face-to-face social interactions",
            "Practice meditation or mindfulness to manage stress and anxiety",
            "Establish a bedtime routine that doesn't involve screens"
        ]
    }
    
    return suggestions.get(risk_level, [])