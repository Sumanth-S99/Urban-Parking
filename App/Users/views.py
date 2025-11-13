from django.shortcuts import render
from django.contrib.auth.decorators import login_required
import pandas as pd
import joblib
from .models import ParkingPrediction
from django.db.models import Count

# Create your views here.
def userhome(request):
    user = request.user
    return render(request, 'User/userhome.html', {'user':user})

@login_required
def prediction(request):
    context = {}

    if request.method == 'POST':
        # Extract form data from frontend
        hour = int(request.POST.get('hour'))
        day_of_week = int(request.POST.get('day_of_week'))
        month = int(request.POST.get('month'))
        capacity = int(request.POST.get('capacity'))
        queue_length = int(request.POST.get('queue_length'))
        traffic_condition_nearby = int(request.POST.get('traffic_condition_nearby'))
        is_special_day = int(request.POST.get('is_special_day'))
        system_code_number = int(request.POST.get('system_code_number'))
        vehicle_type = int(request.POST.get('vehicle_type'))

        # Prepare input
        user_input = {
            'Hour': hour,
            'DayOfWeek': day_of_week,
            'Month': month,
            'Capacity': capacity,
            'QueueLength': queue_length,
            'TrafficConditionNearby': traffic_condition_nearby,
            'IsSpecialDay': is_special_day,
            'SystemCodeNumber': system_code_number,
            'VehicleType': vehicle_type
        }

        try:
            # Load model components
            model = joblib.load("model/mlp_parking_model.pkl")
            scaler = joblib.load("model/scaler.pkl")
            label_encoders = joblib.load("model/label_encoders.pkl")

            input_df = pd.DataFrame([user_input])
            input_scaled = scaler.transform(input_df)
            predicted_value = model.predict(input_scaled)[0]

            # Save to database
            ParkingPrediction.objects.create(
                user=request.user,
                hour=hour,
                day_of_week=day_of_week,
                month=month,
                capacity=capacity,
                queue_length=queue_length,
                traffic_condition_nearby=traffic_condition_nearby,
                is_special_day=is_special_day,
                system_code_number=system_code_number,
                vehicle_type=vehicle_type,
                predicted_occupancy=predicted_value
            )

            # Add result to context
            context['prediction'] = predicted_value
            context['success'] = True

        except Exception as e:
            context['error'] = f"Error during prediction: {e}"

    return render(request, 'User/prediction.html', context)

def datavisulization(request):
    return render(request, 'User/datavisulization.html')

def exsisting(request):
    return render(request, 'User/exsisting.html')

def proposed(request):
    return render(request, 'User/proposed.html')

@login_required
def history(request):
    user_predictions = ParkingPrediction.objects.filter(user=request.user).order_by('-created_at')
    context = {
        'predictions': user_predictions
    }
    return render(request, 'User/history.html', context)

@login_required
def analytics(request):
    data = (
        ParkingPrediction.objects
        .filter(user=request.user)
        .values('predicted_occupancy')
        .annotate(count=Count('predicted_occupancy'))
    )

    labels = [d['predicted_occupancy'] for d in data]
    counts = [d['count'] for d in data]

    context = {
        'labels': labels,
        'counts': counts
    }

    return render(request, 'User/analytics.html', context)