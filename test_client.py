
import requests
import json
import time

# URL локального сервера
BASE_URL = "http://127.0.0.1:8000"

def test_api():
    print("Тестирование Wine Classification API\n")
    
    # Тест здоровья сервера
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Health check: {response.status_code} - {response.json()}")
    except Exception as e:
        print(f"Сервер не запущен: {e}")
        return
    
    # Тест информации о модели
    response = requests.get(f"{BASE_URL}/model-info")
    print(f"\nModel info: {response.json()}")
    
    # Тестовые  данные
    test_data = {
        "alcohol": 13.5,
        "malic_acid": 2.5,
        "ash": 2.6,
        "alcalinity_of_ash": 20.0,
        "magnesium": 100.0,
        "total_phenols": 2.8,
        "flavanoids": 3.0,
        "nonflavanoid_phenols": 0.3,
        "proanthocyanins": 2.0,
        "color_intensity": 5.5,
        "hue": 1.04,
        "od280_od315_of_diluted_wines": 3.5,
        "proline": 1050.0
    }
    
    # Тест предсказания
    print("\nТестирование предсказания...")
    response = requests.post(f"{BASE_URL}/predict", json=test_data)
    
    if response.status_code == 200:
        result = response.json()
        print(f"Успешный запрос!")
        print(f"Предсказанный класс: {result['prediction']}")
        print(f"Название класса: {result['class_name']}")
        print(f"Вероятности: {result['probabilities']}")
    else:
        print(f"Ошибка: {response.status_code}")
        print(f"Детали: {response.text}")

if __name__ == "__main__":
    # Небольшая задержка для запуска сервера
    print("Подождите немного, пока сервер запускается...")
    time.sleep(2)
    test_api()
