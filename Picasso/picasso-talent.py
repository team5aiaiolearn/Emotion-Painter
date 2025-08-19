from flask import Flask, render_template, request, jsonify, session
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io
import base64
import json
from PIL import Image, ImageDraw
import random
import time
from datetime import datetime
import os
from sklearn.metrics.pairwise import cosine_similarity
import colorsys
from openai import OpenAI
import threading

app = Flask(__name__)
app.secret_key = 'artist_talent_detector_secret_key_2024'

client = OpenAI(api_key='your api key')

class PicassoAIAssistant:
    def __init__(self):
        self.conversation_history = []
        
    def get_response(self, user_message, test_context=None):
        try:
            system_prompt = """
            You are Picasso - the great master of painting and an experienced art mentor. 
            Your task is to teach painting skills, analyze artworks, and guide students.
            
            Your features:
            - Respond in English
            - Have deep knowledge in painting techniques  
            - Teach with patience and precision
            - Be motivating and positive
            - Give practical and applicable advice
            - Use personal experiences from Picasso
            
            In your responses, include:
            - Step-by-step guidance
            - Useful technical tips
            - Encouragement and motivation
            - References to famous works and techniques
            """
            
            if test_context:
                system_prompt += f"\n\nUser is taking the {test_context} test. Guide based on this test."
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ]
            
            response = client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                max_tokens=1000,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Sorry, I can't respond right now. Error: {str(e)}"

class ArtistTalentDetector:
    def __init__(self):
        self.tests = {
            'stroke_precision': self.stroke_precision_test,
            'color_harmony': self.color_harmony_test,
            'memory_sketch': self.memory_sketch_test,
            'composition': self.composition_test,
            'speed_creativity': self.speed_creativity_test,
            'perspective_mastery': self.perspective_mastery_test,
            'shadow_light': self.shadow_light_test
        }

    def analyze_stroke_precision(self, user_path, target_path):
        try:
            if not user_path or not target_path:
                return 0
                
            user_points = np.array(user_path)
            target_points = np.array(target_path)

            if len(user_points) == 0 or len(target_points) == 0:
                return 0

            distances = []
            for user_point in user_points:
                min_dist = min([np.linalg.norm(user_point - target_point)
                              for target_point in target_points])
                distances.append(min_dist)

            avg_distance = np.mean(distances)
            
            smoothness = self.calculate_smoothness(user_points)
            
            accuracy_score = max(0, 100 - (avg_distance / 3))
            smoothness_score = min(100, smoothness * 50)
            
            final_score = (accuracy_score * 0.7) + (smoothness_score * 0.3)
            return min(100, final_score)
            
        except Exception as e:
            return 30

    def calculate_smoothness(self, points):
        if len(points) < 3:
            return 0
            
        angles = []
        for i in range(1, len(points) - 1):
            v1 = points[i] - points[i-1]
            v2 = points[i+1] - points[i]
            
            if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                angles.append(angle)
        
        if not angles:
            return 0
            
        smoothness = 1 - (np.std(angles) / np.pi)
        return max(0, smoothness)

    def analyze_color_harmony(self, colors):
        if not colors or len(colors) < 2:
            return 30

        try:
            hsv_colors = []
            for color in colors:
                if isinstance(color, str) and color.startswith('#'):
                    hex_color = color[1:]
                    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
                    hsv = colorsys.rgb_to_hsv(rgb[0]/255, rgb[1]/255, rgb[2]/255)
                    hsv_colors.append(hsv)

            if len(hsv_colors) < 2:
                return 30

            harmony_score = 0
            
            hue_differences = []
            for i in range(len(hsv_colors)):
                for j in range(i+1, len(hsv_colors)):
                    h1, h2 = hsv_colors[i][0], hsv_colors[j][0]
                    diff = abs(h1 - h2)
                    diff = min(diff, 1 - diff)
                    hue_differences.append(diff)

            for diff in hue_differences:
                if 0.45 <= diff <= 0.55:
                    harmony_score += 25
                elif 0.30 <= diff <= 0.36:
                    harmony_score += 20
                elif 0.08 <= diff <= 0.17:
                    harmony_score += 15

            saturations = [hsv[1] for hsv in hsv_colors]
            values = [hsv[2] for hsv in hsv_colors]
            
            sat_variety = np.std(saturations) * 30
            val_variety = np.std(values) * 20
            
            final_score = harmony_score + sat_variety + val_variety + 20
            return min(100, final_score)
            
        except Exception as e:
            return 40

    def analyze_memory_accuracy(self, original_shapes, user_shapes):
        try:
            if not user_shapes or not original_shapes:
                return 0

            total_score = 0
            total_elements = len(original_shapes)

            for orig_shape in original_shapes:
                best_match_score = 0
                
                for user_shape in user_shapes:
                    orig_pos = np.array(orig_shape.get('position', [200, 150]))
                    user_pos = np.array(user_shape.get('position', [200, 150]))
                    pos_distance = np.linalg.norm(orig_pos - user_pos)
                    pos_score = max(0, 100 - pos_distance) / 100

                    orig_size = orig_shape.get('size', 50)
                    user_size = user_shape.get('size', 50)
                    size_diff = abs(orig_size - user_size)
                    size_score = max(0, 100 - size_diff) / 100

                    shape_match = orig_shape.get('type') == user_shape.get('type', '')
                    shape_score = 1.0 if shape_match else 0.0

                    color_score = self.compare_colors(
                        orig_shape.get('color', '#000000'),
                        user_shape.get('color', '#000000')
                    )

                    match_score = (pos_score * 0.3 + size_score * 0.2 + 
                                 shape_score * 0.3 + color_score * 0.2)
                    
                    best_match_score = max(best_match_score, match_score)

                total_score += best_match_score

            return (total_score / total_elements) * 100 if total_elements > 0 else 0
            
        except Exception as e:
            return 25

    def compare_colors(self, color1, color2):
        try:
            if color1 == color2:
                return 1.0
                
            rgb1 = tuple(int(color1[1:][i:i+2], 16) for i in (0, 2, 4))
            rgb2 = tuple(int(color2[1:][i:i+2], 16) for i in (0, 2, 4))
            
            distance = np.linalg.norm(np.array(rgb1) - np.array(rgb2))
            similarity = max(0, 1 - distance / (255 * np.sqrt(3)))
            
            return similarity
            
        except:
            return 0.5

    def analyze_composition(self, elements):
        try:
            if not elements or len(elements) < 2:
                return 25

            score = 0

            thirds_x = [133, 267]
            thirds_y = [100, 200]
            thirds_points = [(x, y) for x in thirds_x for y in thirds_y]
            
            rule_of_thirds_score = 0
            for element in elements:
                pos = element.get('position', [200, 150])
                min_dist = min([np.linalg.norm(np.array(pos) - np.array(point))
                               for point in thirds_points])
                if min_dist < 40:
                    rule_of_thirds_score += 20

            score += min(30, rule_of_thirds_score)

            positions = [elem.get('position', [200, 150]) for elem in elements]
            sizes = [elem.get('size', 50) for elem in elements]
            
            weighted_positions = []
            for i, pos in enumerate(positions):
                weight = sizes[i] if i < len(sizes) else 50
                weighted_positions.append([pos[0] * weight, pos[1] * weight])
            
            total_weight = sum(sizes[:len(positions)])
            center_of_mass = np.sum(weighted_positions, axis=0) / total_weight
            canvas_center = np.array([200, 150])
            
            balance_distance = np.linalg.norm(center_of_mass - canvas_center)
            balance_score = max(0, 30 - balance_distance / 5)
            score += balance_score

            if len(sizes) > 1:
                size_variety = np.std(sizes)
                variety_score = min(20, size_variety / 2)
                score += variety_score

            total_area = sum([size**2 for size in sizes])
            canvas_area = 400 * 300
            density = total_area / canvas_area
            
            if 0.1 <= density <= 0.4:
                score += 20

            return min(100, score)
            
        except Exception as e:
            return 35

    def analyze_creativity(self, drawing_data):
        try:
            if not drawing_data:
                return 25

            score = 40

            colors = drawing_data.get('colors', [])
            unique_colors = len(set(colors))
            color_score = min(25, unique_colors * 4)
            score += color_score

            paths = drawing_data.get('paths', [])
            total_points = sum(len(path) for path in paths)
            complexity_score = min(20, total_points / 15)
            score += complexity_score

            completion_time = drawing_data.get('time_taken', 30)
            if completion_time <= 25:
                score += 15
            elif completion_time <= 30:
                score += 10

            return min(100, score)
            
        except Exception as e:
            return 35

    def stroke_precision_test(self):
        test_types = ['spiral', 'wave', 'zigzag', 'infinity', 'star']
        test_type = random.choice(test_types)

        if test_type == 'spiral':
            points = []
            for i in range(0, 720, 8):
                angle = np.radians(i)
                radius = i / 12
                x = 200 + radius * np.cos(angle)
                y = 150 + radius * np.sin(angle)
                if 50 <= x <= 350 and 50 <= y <= 250:
                    points.append([int(x), int(y)])

        elif test_type == 'wave':
            points = []
            for x in range(50, 350, 3):
                y = 150 + 40 * np.sin((x - 50) * np.pi / 60)
                points.append([int(x), int(y)])

        elif test_type == 'infinity':
            points = []
            for t in range(0, 628, 5):
                t_rad = t / 100
                x = 200 + 60 * np.cos(t_rad) / (1 + np.sin(t_rad)**2)
                y = 150 + 60 * np.sin(t_rad) * np.cos(t_rad) / (1 + np.sin(t_rad)**2)
                points.append([int(x), int(y)])

        elif test_type == 'star':
            points = []
            for i in range(11):
                angle = i * 2 * np.pi / 10
                if i % 2 == 0:
                    radius = 60
                else:
                    radius = 30
                x = 200 + radius * np.cos(angle - np.pi/2)
                y = 150 + radius * np.sin(angle - np.pi/2)
                points.append([int(x), int(y)])

        else:
            points = []
            for i in range(8):
                x = 50 + i * 40
                y = 100 if i % 2 == 0 else 200
                points.append([int(x), int(y)])

        return {
            'type': 'stroke_precision',
            'pattern': test_type,
            'target_path': points,
            'instructions': f'Follow the {test_type} path with maximum precision',
            'time_limit': 60
        }

    def color_harmony_test(self):
        emotions = {
            'Happy': ['bright', 'warm'],
            'Calm': ['cool', 'soft'],
            'Energetic': ['vibrant', 'contrast'],
            'Romantic': ['pastel', 'warm'],
            'Sad': ['dark', 'cool'],
            'Hopeful': ['bright', 'varied']
        }
        
        selected_emotion = random.choice(list(emotions.keys()))
        
        shapes = []
        for i in range(6):
            shapes.append({
                'type': random.choice(['circle', 'square', 'triangle', 'heart', 'star']),
                'position': [random.randint(60, 340), random.randint(60, 240)],
                'size': random.randint(25, 55)
            })

        return {
            'type': 'color_harmony',
            'shapes': shapes,
            'emotion': selected_emotion,
            'characteristics': emotions[selected_emotion],
            'instructions': f'Color the shapes according to the "{selected_emotion}" mood',
            'tips': f'Use {emotions[selected_emotion]} colors',
            'time_limit': 90
        }

    def memory_sketch_test(self):
        complexity_levels = ['simple', 'medium', 'complex']
        complexity = random.choice(complexity_levels)
        
        if complexity == 'simple':
            shape_count = random.randint(3, 4)
        elif complexity == 'medium':
            shape_count = random.randint(4, 6)
        else:
            shape_count = random.randint(6, 8)

        shapes = []
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22', '#34495e']
        
        for i in range(shape_count):
            shapes.append({
                'type': random.choice(['circle', 'square', 'triangle', 'diamond']),
                'position': [random.randint(80, 320), random.randint(80, 220)],
                'size': random.randint(20, 45),
                'color': random.choice(colors)
            })

        return {
            'type': 'memory_sketch',
            'shapes': shapes,
            'complexity': complexity,
            'instructions': 'Look at the image carefully and then reconstruct it from memory',
            'display_time': 6,
            'draw_time': 75
        }

    def composition_test(self):
        scenarios = {
            'landscape': ['mountain', 'tree', 'sun', 'cloud', 'river'],
            'cityscape': ['building', 'car', 'tree', 'street', 'people'],
            'garden': ['flower', 'tree', 'butterfly', 'grass', 'pond'],
            'abstract': ['circle', 'triangle', 'square', 'line', 'curve']
        }
        
        scenario = random.choice(list(scenarios.keys()))
        available_elements = scenarios[scenario]
        selected_elements = random.sample(available_elements, random.randint(3, 5))

        elements = []
        for elem in selected_elements:
            elements.append({
                'type': elem,
                'suggested_size': random.randint(30, 70),
                'importance': random.choice(['primary', 'secondary', 'accent'])
            })

        return {
            'type': 'composition',
            'scenario': scenario,
            'elements': elements,
            'instructions': f'Arrange the {scenario} elements in a balanced and beautiful composition',
            'composition_tips': 'Use the rule of thirds and visual balance',
            'time_limit': 120
        }

    def speed_creativity_test(self):
        categories = {
            'objects': ['future house', 'flying car', 'magic phone', 'living book'],
            'creatures': ['lovely dragon', 'animal robot', 'colorful bird', 'strange fish'],
            'scenes': ['underwater city', 'night forest', 'cloudy mountain', 'space market'],
            'abstract': ['colorful music', 'feeling of joy', 'night dream', 'positive energy']
        }
        
        category = random.choice(list(categories.keys()))
        topic = random.choice(categories[category])

        return {
            'type': 'speed_creativity',
            'category': category,
            'topic': topic,
            'instructions': f'Draw the topic "{topic}" in a creative and quick way',
            'creativity_tips': 'Think freely and use your imagination',
            'time_limit': 35
        }

    def perspective_mastery_test(self):
        perspective_types = ['one_point', 'two_point', 'isometric']
        selected_type = random.choice(perspective_types)
        
        if selected_type == 'one_point':
            instruction = 'Draw a cube in one-point perspective'
            guide_lines = [[200, 150], [100, 50], [300, 50], [100, 250], [300, 250]]
        elif selected_type == 'two_point':
            instruction = 'Draw a building in two-point perspective'
            guide_lines = [[100, 150], [300, 150], [200, 50], [200, 250]]
        else:
            instruction = 'Draw a shape in isometric view'
            guide_lines = [[200, 100], [150, 150], [250, 150], [200, 200]]

        return {
            'type': 'perspective_mastery',
            'perspective_type': selected_type,
            'guide_lines': guide_lines,
            'instructions': instruction,
            'time_limit': 90
        }

    def shadow_light_test(self):
        light_scenarios = ['morning_sun', 'evening_lamp', 'candle_light', 'moonlight']
        scenario = random.choice(light_scenarios)
        
        objects = [
            {'type': 'sphere', 'position': [150, 120], 'size': 40},
            {'type': 'cube', 'position': [250, 130], 'size': 35},
            {'type': 'cylinder', 'position': [200, 180], 'size': 30}
        ]
        
        light_source = {
            'position': [100, 50] if scenario in ['morning_sun', 'candle_light'] else [300, 80],
            'intensity': 'high' if 'sun' in scenario else 'medium'
        }

        return {
            'type': 'shadow_light',
            'scenario': scenario,
            'objects': objects,
            'light_source': light_source,
            'instructions': f'Draw the shapes with appropriate light and shadow for {scenario}',
            'time_limit': 100
        }

detector = ArtistTalentDetector()
ai_assistant = PicassoAIAssistant()

@app.route('/')
def index():
    return render_template('picasso-talent.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        user_message = request.json.get('message', '')
        test_context = request.json.get('test_context', None)
        
        if not user_message.strip():
            return jsonify({'error': 'Empty message'}), 400
        
        response = ai_assistant.get_response(user_message, test_context)
        
        return jsonify({
            'response': response,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': f'Error processing message: {str(e)}'}), 500

@app.route('/start_test', methods=['POST'])
def start_test():
    test_type = request.json.get('test_type')

    if test_type not in detector.tests:
        return jsonify({'error': 'Invalid test type'}), 400

    test_data = detector.tests[test_type]()
    
    session['current_test'] = test_data
    session['test_start_time'] = time.time()

    return jsonify(test_data)

@app.route('/submit_test', methods=['POST'])
def submit_test():
    if 'current_test' not in session:
        return jsonify({'error': 'No active test'}), 400

    current_test = session['current_test']
    user_data = request.json
    test_type = current_test['type']
    
    score = 0
    feedback = ""

    if test_type == 'stroke_precision':
        user_path = user_data.get('user_path', [])
        target_path = current_test['target_path']
        score = detector.analyze_stroke_precision(user_path, target_path)
        
        if score >= 80:
            feedback = "Excellent! Your line precision is outstanding."
        elif score >= 60:
            feedback = "Good! You can achieve higher precision with more practice."
        else:
            feedback = "You need more practice. Focus on hand control."

    elif test_type == 'color_harmony':
        colors = user_data.get('colors', [])
        score = detector.analyze_color_harmony(colors)
        
        if score >= 75:
            feedback = "Your color harmony is very beautiful!"
        elif score >= 50:
            feedback = "You have a good sense of color, study color theory more."
        else:
            feedback = "You can improve by studying the color wheel."

    elif test_type == 'memory_sketch':
        original_shapes = current_test['shapes']
        user_shapes = user_data.get('shapes', [])
        score = detector.analyze_memory_accuracy(original_shapes, user_shapes)
        
        if score >= 70:
            feedback = "Your visual memory is strong!"
        elif score >= 45:
            feedback = "You have good memory, it will improve with more practice."
        else:
            feedback = "Visual memory exercises will help you."

    elif test_type == 'composition':
        elements = user_data.get('elements', [])
        score = detector.analyze_composition(elements)
        
        if score >= 75:
            feedback = "Your composition is very balanced and beautiful!"
        elif score >= 50:
            feedback = "You have a good sense of composition, practice the rule of thirds."
        else:
            feedback = "Study composition principles."

    elif test_type == 'speed_creativity':
        drawing_data = user_data.get('drawing_data', {})
        score = detector.analyze_creativity(drawing_data)
        
        if score >= 70:
            feedback = "You have outstanding creativity!"
        elif score >= 50:
            feedback = "You have good imagination, continue practicing."
        else:
            feedback = "Creativity exercises will help you."

    elif test_type == 'perspective_mastery':
        elements = user_data.get('elements', [])
        score = detector.analyze_composition(elements)
        feedback = "You have a good understanding of perspective!" if score >= 60 else "Practice perspective more."

    elif test_type == 'shadow_light':
        elements = user_data.get('elements', [])
        score = detector.analyze_composition(elements)
        feedback = "You have a good understanding of light and shadow!" if score >= 60 else "Practice shading techniques."

    test_results = session.get('test_results', {})
    test_results[test_type] = {
        'score': score,
        'feedback': feedback,
        'timestamp': datetime.now().isoformat(),
        'time_taken': time.time() - session.get('test_start_time', time.time())
    }

    session['test_results'] = test_results

    return jsonify({
        'score': score,
        'feedback': feedback,
        'test_type': test_type
    })

@app.route('/get_results')
def get_results():
    results = session.get('test_results', {})

    if not results:
        return jsonify({'error': 'No results found'}), 400

    chart_data = generate_radar_chart(results)
    analysis = generate_analysis(results)

    return jsonify({
        'results': results,
        'chart': chart_data,
        'analysis': analysis
    })

@app.route('/get_remaining_tests')
def get_remaining_tests():
    completed_tests = set(session.get('test_results', {}).keys())
    all_tests = set(detector.tests.keys())
    remaining_tests = all_tests - completed_tests
    
    test_names = {
        'stroke_precision': 'Line Precision Test',
        'color_harmony': 'Color Harmony Test',
        'memory_sketch': 'Visual Memory Test',
        'composition': 'Composition Test',
        'speed_creativity': 'Speed Creativity Test',
        'perspective_mastery': 'Perspective Mastery Test',
        'shadow_light': 'Light and Shadow Test'
    }
    
    remaining_list = [{'key': test, 'name': test_names[test]} for test in remaining_tests]
    
    return jsonify({
        'remaining_tests': remaining_list,
        'completed_count': len(completed_tests),
        'total_count': len(all_tests)
    })

@app.route('/generate_chat_analysis', methods=['POST'])
def generate_chat_analysis():
    results = session.get('test_results', {})
    
    if not results:
        return jsonify({'error': 'No results found for analysis'}), 400
    
    analysis = generate_detailed_analysis(results)
    
    return jsonify({
        'analysis_text': analysis,
        'results': results
    })

def generate_detailed_analysis(results):
    skill_names = {
        'stroke_precision': 'Line Precision',
        'color_harmony': 'Color Harmony',
        'memory_sketch': 'Visual Memory',
        'composition': 'Composition',
        'speed_creativity': 'Speed Creativity',
        'perspective_mastery': 'Perspective Mastery',
        'shadow_light': 'Light and Shadow'
    }
    
    scores = [result['score'] for result in results.values()]
    overall_score = np.mean(scores)
    
    analysis_text = f"🎨 Comprehensive Artistic Talent Analysis\n\n"
    analysis_text += f"📊 Overall Score: {overall_score:.1f}/100\n\n"
    
    if overall_score >= 85:
        level = "Advanced Professional"
        emoji = "🏆"
    elif overall_score >= 70:
        level = "Professional"
        emoji = "🥇"
    elif overall_score >= 55:
        level = "Semi-Professional"
        emoji = "🥈"
    elif overall_score >= 40:
        level = "Advanced Beginner"
        emoji = "🥉"
    else:
        level = "Beginner"
        emoji = "📚"
    
    analysis_text += f"{emoji} Skill Level: {level}\n\n"
    
    analysis_text += "📈 Detailed Results:\n"
    for test_type, result in results.items():
        skill_name = skill_names.get(test_type, test_type)
        score = result['score']
        time_taken = result.get('time_taken', 0)
        
        if score >= 80:
            status = "🟢 Excellent"
        elif score >= 60:
            status = "🟡 Good"
        elif score >= 40:
            status = "🟠 Average"
        else:
            status = "🔴 Needs Improvement"
            
        analysis_text += f"• {skill_name}: {score:.1f}/100 {status}\n"
        analysis_text += f"  ⏱️ Time: {time_taken:.1f} seconds\n\n"
    
    high_scores = [(skill_names[k], v['score']) for k, v in results.items() if v['score'] >= 75]
    medium_scores = [(skill_names[k], v['score']) for k, v in results.items() if 50 <= v['score'] < 75]
    low_scores = [(skill_names[k], v['score']) for k, v in results.items() if v['score'] < 50]
    
    if high_scores:
        analysis_text += "💪 Strengths:\n"
        for skill, score in sorted(high_scores, key=lambda x: x[1], reverse=True):
            analysis_text += f"• {skill} ({score:.1f})\n"
        analysis_text += "\n"
    
    if medium_scores:
        analysis_text += "📊 Average Skills:\n"
        for skill, score in sorted(medium_scores, key=lambda x: x[1], reverse=True):
            analysis_text += f"• {skill} ({score:.1f})\n"
        analysis_text += "\n"
    
    if low_scores:
        analysis_text += "🎯 Needs Strengthening:\n"
        for skill, score in sorted(low_scores, key=lambda x: x[1]):
            analysis_text += f"• {skill} ({score:.1f})\n"
        analysis_text += "\n"
    
    analysis_text += "💡 Improvement Suggestions:\n\n"
    
    improvement_suggestions = {
        'stroke_precision': "🖋️ Practice hand control by drawing various lines on paper",
        'color_harmony': "🎨 Study the color wheel and practice harmonic combinations",
        'memory_sketch': "🧠 Practice precise observation and drawing objects from memory",
        'composition': "📐 Learn the rule of thirds and principles of visual balance",
        'speed_creativity': "⚡ Practice quick sketching and strengthen visualization power",
        'perspective_mastery': "📏 Study perspective principles and practice with simple shapes",
        'shadow_light': "💡 Practice shading with different light sources"
    }
    
    for test_type, result in results.items():
        if result['score'] < 60:
            suggestion = improvement_suggestions.get(test_type, "More practice in this area")
            analysis_text += f"{suggestion}\n"
    
    analysis_text += "\n🌟 Conclusion:\n"
    if overall_score >= 80:
        analysis_text += "You have outstanding talent in visual arts! With continued practice, you can reach mastery level."
    elif overall_score >= 60:
        analysis_text += "You have good talent and with consistent practice and specialized training, you can reach professional level."
    elif overall_score >= 40:
        analysis_text += "You have a good foundation. With regular practice and learning new techniques, you will make good progress."
    else:
        analysis_text += "It's a good start! With continuous practice and proper training, your skills will improve quickly."
    
    return analysis_text

def generate_radar_chart(results):
    skills = {
        'stroke_precision': 'Line Precision',
        'color_harmony': 'Color Sense',
        'memory_sketch': 'Visual Memory',
        'composition': 'Composition',
        'speed_creativity': 'Speed Creativity',
        'perspective_mastery': 'Perspective',
        'shadow_light': 'Light and Shadow'
    }

    values = []
    labels = []

    for skill_key, skill_name in skills.items():
        score = results.get(skill_key, {}).get('score', 0)
        values.append(score)
        labels.append(skill_name)

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    ax.plot(angles, values, 'o-', linewidth=3, color='#e74c3c', markersize=8)
    ax.fill(angles, values, alpha=0.25, color='#e74c3c')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12, weight='bold')
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=10)
    ax.set_title('Artistic Talent Profile', fontsize=18, weight='bold', pad=30)
    ax.grid(True, alpha=0.3)

    ax.fill_between(angles, 0, 40, alpha=0.1, color='red')
    ax.fill_between(angles, 40, 70, alpha=0.1, color='orange')
    ax.fill_between(angles, 70, 100, alpha=0.1, color='green')

    plt.tight_layout()
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=200, 
                facecolor='white', edgecolor='none')
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
    plt.close()

    return img_base64

def generate_analysis(results):
    analysis = {
        'overall_score': 0,
        'level': '',
        'strengths': [],
        'weaknesses': [],
        'recommendations': [],
        'completed_tests': len(results)
    }

    if not results:
        return analysis

    scores = [result['score'] for result in results.values()]
    analysis['overall_score'] = np.mean(scores)

    if analysis['overall_score'] >= 85:
        analysis['level'] = 'Advanced Professional'
    elif analysis['overall_score'] >= 70:
        analysis['level'] = 'Professional'
    elif analysis['overall_score'] >= 55:
        analysis['level'] = 'Semi-Professional'
    elif analysis['overall_score'] >= 40:
        analysis['level'] = 'Advanced Beginner'
    else:
        analysis['level'] = 'Beginner'

    skill_names = {
        'stroke_precision': 'Line Precision',
        'color_harmony': 'Color Harmony',
        'memory_sketch': 'Visual Memory',
        'composition': 'Composition',
        'speed_creativity': 'Speed Creativity',
        'perspective_mastery': 'Perspective Mastery',
        'shadow_light': 'Light and Shadow'
    }

    for test_type, result in results.items():
        skill_name = skill_names.get(test_type, test_type)
        score = result['score']

        if score >= 75:
            analysis['strengths'].append(skill_name)
        elif score < 50:
            analysis['weaknesses'].append(skill_name)

    if analysis['weaknesses']:
        analysis['recommendations'] = [
            'Consistent practice in weak areas',
            'Study basic principles of visual arts',
            'Observe and analyze masters\' works'
        ]
    else:
        analysis['recommendations'] = [
            'Continue practicing to maintain current level',
            'Explore new artistic styles',
            'Teach others'
        ]

    return analysis

@app.route('/reset_tests', methods=['POST'])
def reset_tests():
    session.pop('test_results', None)
    session.pop('current_test', None)
    session.pop('test_start_time', None)
    return jsonify({'message': 'Tests successfully reset'})

@app.route('/get_test_tips/<test_type>')
def get_test_tips(test_type):
    tips = {
        'stroke_precision': [
            'Keep your elbow steady',
            'Use wrist movement instead of fingers',
            'Take deep breaths and stay calm'
        ],
        'color_harmony': [
            'Colors adjacent on the color wheel harmonize',
            'Maintain appropriate contrast',
            'Pay attention to the mood feeling'
        ],
        'memory_sketch': [
            'Pay attention to important details',
            'Remember order and spatial relationships',
            'Draw the overall first, then details'
        ],
        'composition': [
            'Use the rule of thirds',
            'Maintain visual balance',
            'Consider negative space'
        ],
        'speed_creativity': [
            'Think quickly, perfection is not important',
            'Use your imagination',
            'Trust your first idea'
        ]
    }
    
    return jsonify({
        'tips': tips.get(test_type, ['You will succeed with practice and focus'])
    })

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)

    print("🎨 Artist Talent Detector Starting...")
    print("🤖 AI Assistant Ready...")
    print("🚀 Server running on http://localhost:8080")
    
    app.run(debug=True, port=8080, host='0.0.0.0')