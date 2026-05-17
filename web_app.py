

import os
import shutil
import tempfile
from flask import Flask, render_template_string, request, send_file, jsonify
import pandas as pd
import torch

from TEST_API_MODULE import TestGenerator

app = Flask(__name__)

# Глобальный экземпляр генератора (загружается при старте)
generator = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Генератор тестов на основе статей</title>
    <meta charset="utf-8">
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        h1 { color: #333; }
        .form-group { margin-bottom: 15px; }
        label { display: inline-block; width: 200px; font-weight: bold; }
        input, select { width: 250px; padding: 5px; }
        .param-group { margin-left: 20px; margin-bottom: 10px; background: #f9f9f9; padding: 10px; border-radius: 5px; }
        .param-group label { width: auto; margin-right: 10px; }
        button { padding: 10px 20px; background-color: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
        button:hover { background-color: #0056b3; }
        .status { margin-top: 20px; font-weight: bold; }
        .error { color: red; }
        .success { color: green; }
    </style>
</head>
<body>
    <h1>📚 Генерация тестовых вопросов из новостных статей</h1>
    <form id="genForm" method="post" enctype="multipart/form-data">
        <div class="form-group">
            <label>🌐 URL страницы новостей:</label>
            <input type="text" name="base_url" value="https://cok-niime.ru/news.php" required>
        </div>
        <div class="form-group">
            <label>📄 Максимум статей:</label>
            <input type="number" name="max_articles" value="5" min="1" max="20" required>
        </div>
        <div class="form-group">
            <label>❓ Количество вопросов (single):</label>
            <input type="number" name="num_single" value="4" min="0" max="10" required>
        </div>
        <div class="form-group">
            <label>❓❓ Количество вопросов (multi):</label>
            <input type="number" name="num_multi" value="4" min="0" max="10" required>
        </div>
        <div class="form-group">
            <label>🔗 Количество заданий на соотнесение:</label>
            <input type="number" name="num_matching" value="2" min="0" max="5" required>
        </div>

        <h3>⚙️ Дополнительные параметры генерации</h3>
        <div class="param-group">
            <label>🎲 do_sample (вкл/выкл):</label>
            <select name="do_sample">
                <option value="true">True (случайная)</option>
                <option value="false" selected>False (детерминированная)</option>
            </select>
            <label>🌡️ temperature:</label>
            <input type="text" name="temperature" value="0.7" placeholder="0.0-1.0">
            <label>🎯 top_p:</label>
            <input type="text" name="top_p" value="0.9" placeholder="0.0-1.0">
            <label>🔄 max_retries:</label>
            <input type="number" name="max_retries" value="5" min="1" max="10">
        </div>

        <button type="submit">🚀 Запустить генерацию</button>
    </form>
    <div id="status" class="status"></div>

    <script>
        const form = document.getElementById('genForm');
        const statusDiv = document.getElementById('status');

        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            statusDiv.innerHTML = '⏳ Генерация началась, это может занять несколько минут...';
            statusDiv.className = 'status';
            
            const formData = new FormData(form);
            try {
                const response = await fetch('/generate', {
                    method: 'POST',
                    body: formData
                });
                
                if (response.ok) {
                    // Если успех – скачиваем файл
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'generated_tests.xlsx';
                    document.body.appendChild(a);
                    a.click();
                    a.remove();
                    window.URL.revokeObjectURL(url);
                    statusDiv.innerHTML = '✅ Генерация завершена! Файл скачан.';
                    statusDiv.className = 'status success';
                } else {
                    const errorText = await response.text();
                    statusDiv.innerHTML = '❌ Ошибка: ' + errorText;
                    statusDiv.className = 'status error';
                }
            } catch (err) {
                statusDiv.innerHTML = '❌ Ошибка соединения: ' + err.message;
                statusDiv.className = 'status error';
            }
        });
    </script>
</body>
</html>
"""

def get_generator():
    """Ленивая загрузка генератора (при первом вызове)."""
    global generator
    if generator is None:
        print("Загрузка модели... (это займёт некоторое время)")
        generator = TestGenerator()
    return generator

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/generate', methods=['POST'])
def generate():
    try:
        # Получаем параметры из формы
        base_url = request.form.get('base_url', 'https://cok-niime.ru/news.php')
        max_articles = int(request.form.get('max_articles', 5))
        num_single = int(request.form.get('num_single', 4))
        num_multi = int(request.form.get('num_multi', 4))
        num_matching = int(request.form.get('num_matching', 2))

        # Дополнительные параметры
        do_sample = request.form.get('do_sample') == 'true'
        temperature = request.form.get('temperature')
        top_p = request.form.get('top_p')
        max_retries = int(request.form.get('max_retries', 5))

        # Преобразуем temperature и top_p в float, если заданы
        temp_val = None
        top_p_val = None
        if temperature and temperature.strip():
            temp_val = float(temperature)
        if top_p and top_p.strip():
            top_p_val = float(top_p)

        # Собираем kwargs для разных типов вопросов
        common_kwargs = {
            "max_retries": max_retries,
            "do_sample": do_sample,
            "temperature": temp_val,
            "top_p": top_p_val
        }
        # Можно раздельно, но пока используем одинаковые для всех типов
        single_kwargs = common_kwargs.copy()
        multi_kwargs = common_kwargs.copy()
        matching_kwargs = common_kwargs.copy()

        # Загружаем модель (если ещё не загружена)
        gen = get_generator()

        # Генерируем и сохраняем во временный файл
        with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
            output_path = tmp.name

        df = gen.process_and_save(
            base_url=base_url,
            max_articles=max_articles,
            output_file=output_path,
            num_single=num_single,
            num_multi=num_multi,
            num_matching=num_matching,
            single_kwargs=single_kwargs,
            multi_kwargs=multi_kwargs,
            matching_kwargs=matching_kwargs
        )

        # Отправляем файл
        return send_file(
            output_path,
            as_attachment=True,
            download_name="generated_tests.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return str(e), 500
    finally:
        # Удаляем временный файл после отправки (Flask удалит его после отправки автоматически)
        if 'output_path' in locals() and os.path.exists(output_path):
            os.unlink(output_path)

if __name__ == '__main__':
    # При старте сразу загружаем модель, чтобы не заставлять ждать при первом запросе
    get_generator()
    app.run(host='0.0.0.0', port=8000, debug=False)