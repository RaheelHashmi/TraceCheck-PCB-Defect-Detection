import unittest
from io import BytesIO
from app import app


class Inspection(unittest.TestCase):
    def test_workflow(self):
        with app.test_client() as client:
            for url in ['/', '/sample/0/0', '/sample/0/1']:
                with client.get(url) as response:
                    self.assertEqual(response.status_code, 200)
                    if url.endswith('/0'):
                        ref = response.data
                    elif url.endswith('/1'):
                        test = response.data
            for image, expected in [(ref, False), (test, True)]:
                response = client.post('/inspect', data={
                    'ref': (BytesIO(ref), 'ref.jpg'),
                    'test': (BytesIO(image), 'test.jpg')})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(bool(response.json['results']), expected)
            self.assertEqual(client.post('/inspect', data={'threshold':'2'}).status_code, 400)
