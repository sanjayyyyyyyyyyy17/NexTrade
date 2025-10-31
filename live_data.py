import requests, json

url = "https://www.nseindia.com/api/quote-equity?symbol=TCS"
headers = {"User-Agent": "Mozilla/5.0"}
data = requests.get(url, headers=headers).json()

print(data['priceInfo']['lastPrice'])
