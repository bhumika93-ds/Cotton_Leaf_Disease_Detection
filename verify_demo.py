import requests
import json

BASE = 'http://127.0.0.1:5000/api'

print('=============================================')
print('   COMPLETE COTTON SYSTEM VERIFICATION RUN  ')
print('=============================================')

# 1. Health & Model
health = requests.get(f'{BASE}/health').json()
print('\n[1] SYSTEM HEALTH & CNN STATUS:')
print('   Status:', health.get('status'))
print('   Model Loaded:', health.get('model_loaded'))
print('   Classes Count:', health.get('classes_count'))
print('   Classes:', health.get('classes'))

# 2. Registration with Unique Credentials
import time
uniq_suffix = str(int(time.time()))[-6:]
new_user_data = {
    'name': f'Dinesh Deshmukh {uniq_suffix}',
    'phone': f'98{uniq_suffix}12',
    'email': f'dinesh.{uniq_suffix}@cottonai.local',
    'password': 'Demo@12345',
    'village': 'Pulgaon',
    'district': 'Wardha',
    'state': 'Maharashtra'
}
reg_resp = requests.post(f'{BASE}/register', json=new_user_data)
reg_json = reg_resp.json()
print('\n[2] CREATE ACCOUNT TEST: Status =', reg_resp.status_code, 'Success =', reg_json.get('success'), 'User =', reg_json.get('user', {}).get('name'))

# 2b. Verify New User Can Login
new_user_login = requests.post(f'{BASE}/login', json={'identifier': new_user_data['phone'], 'password': 'Demo@12345'}).json()
print('   NEW USER LOGIN VERIFICATION: Success =', new_user_login.get('success'), 'Logged In As =', new_user_login.get('user', {}).get('name'))

# 3. Demo Farmer 1 Login
f1_resp = requests.post(f'{BASE}/login', json={'identifier': 'ramesh.demo@cottonai.local', 'password': 'Demo@12345'})
print('\n[3] DEMO FARMER 1 LOGIN: Status =', f1_resp.status_code, 'User =', f1_resp.json().get('user', {}).get('name'))

# 4. Demo Farmer 2 Login
f2_resp = requests.post(f'{BASE}/login', json={'identifier': 'suresh.demo@cottonai.local', 'password': 'Demo@12345'})
print('\n[4] DEMO FARMER 2 LOGIN: Status =', f2_resp.status_code, 'User =', f2_resp.json().get('user', {}).get('name'))

# 5. Auth Security Tests
bad_pass = requests.post(f'{BASE}/login', json={'identifier': 'ramesh.demo@cottonai.local', 'password': 'WrongPassword'}).status_code
unknown_u = requests.post(f'{BASE}/login', json={'identifier': 'ghost@cotton.org', 'password': 'Demo@12345'}).status_code
print('\n[5] SECURITY REJECTION: Wrong Password =', bad_pass, '(Expected 401), Unknown User =', unknown_u, '(Expected 401)')

# 6. Real CNN Inference on Demo Leaf 1
with open('backend/demo_images/demo_leaf_1.jpg', 'rb') as f:
    pred1 = requests.post(f'{BASE}/predict', files={'image': f}, data={'user_id': 1}).json()
print('\n[6] DEMO IMAGE 1 PREDICTION (Farmer 1):')
print('   Filename: backend/demo_images/demo_leaf_1.jpg')
print('   Predicted Disease:', pred1.get('disease'))
print('   Confidence:', pred1.get('confidence'), '%')
top3_1 = sorted(pred1.get('all_probabilities', {}).items(), key=lambda x: x[1], reverse=True)[:3]
print('   Top 3:', top3_1)

# 7. Real CNN Inference on Demo Leaf 2
with open('backend/demo_images/demo_leaf_2.jpg', 'rb') as f:
    pred2 = requests.post(f'{BASE}/predict', files={'image': f}, data={'user_id': 2}).json()
print('\n[7] DEMO IMAGE 2 PREDICTION (Farmer 2):')
print('   Filename: backend/demo_images/demo_leaf_2.jpg')
print('   Predicted Disease:', pred2.get('disease'))
print('   Confidence:', pred2.get('confidence'), '%')
top3_2 = sorted(pred2.get('all_probabilities', {}).items(), key=lambda x: x[1], reverse=True)[:3]
print('   Top 3:', top3_2)

# 8. Non-Cotton Image Rejection Test
with open('backend/demo_images/non_cotton_test.jpg', 'rb') as f:
    non_cotton_resp = requests.post(f'{BASE}/predict', files={'image': f})
print('\n[8] NON-COTTON LEAF REJECTION TEST: Status =', non_cotton_resp.status_code)
print('   JSON:', non_cotton_resp.json())

# 9. History Segregation
h1 = requests.get(f'{BASE}/history?user_id=1').json()
h2 = requests.get(f'{BASE}/history?user_id=2').json()
print('\n[9] PREDICTION HISTORY SEPARATION:')
print('   Farmer 1 (Ramesh) Scans:', h1.get('count'))
print('   Farmer 2 (Suresh) Scans:', h2.get('count'))

# 10. Dashboard Stats
s1 = requests.get(f'{BASE}/dashboard/stats?user_id=1').json()
s2 = requests.get(f'{BASE}/dashboard/stats?user_id=2').json()
print('\n[10] DASHBOARD STATS:')
print('   Farmer 1: Total =', s1['stats']['total_predictions'], 'Healthy =', s1['stats']['healthy_leaves'], 'Diseased =', s1['stats']['diseased_leaves'])
print('   Farmer 2: Total =', s2['stats']['total_predictions'], 'Healthy =', s2['stats']['healthy_leaves'], 'Diseased =', s2['stats']['diseased_leaves'])

# 11. Logout
logout = requests.post(f'{BASE}/logout').json()
print('\n[11] LOGOUT: Success =', logout.get('success'))

print('\nALL VERIFICATION TESTS COMPLETED.')
