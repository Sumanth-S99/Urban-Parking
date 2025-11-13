from django.db import models
from django.contrib.auth.models import User

class ParkingPrediction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    hour = models.IntegerField()
    day_of_week = models.IntegerField()
    month = models.IntegerField()
    capacity = models.IntegerField()
    queue_length = models.IntegerField()
    traffic_condition_nearby = models.IntegerField()
    is_special_day = models.IntegerField()
    system_code_number = models.IntegerField()
    vehicle_type = models.IntegerField()
    predicted_occupancy = models.CharField(max_length=50)  
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - Predicted: {self.predicted_occupancy}"
