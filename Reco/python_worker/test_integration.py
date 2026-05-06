import requests
import base64

with open('D:\Code\Test_SAMPLE\obj_3_01-0042.STL', 'rb') as f:
    stl_data = f.read()
    stl_base64 = base64.b64encode(stl_data).decode('utf-8')

# 调用 API
response = requests.post('http://localhost:8000/analyze', json={
    'stl_base64': stl_base64,
    'mesh_id': 'test-001',
    'layer_height': 0.2,
    'detect_holes': True,
    'detect_flat_surfaces': True
})

print(response.json())