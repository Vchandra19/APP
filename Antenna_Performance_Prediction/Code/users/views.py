from django.conf import settings
from django.shortcuts import render
import joblib
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
from django.contrib import messages
from .models import UserRegistrationModel
from .models import UserRegistrationModel

# Set up a non-interactive backend for matplotlib
matplotlib.use('Agg')
   # views.py
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score





def training(request):
    # If training is triggered by a button click (GET request)
    if request.method == 'GET':
        # Load dataset
        new_df = pd.read_csv('media/dataset_antenna.csv') 
        x = new_df.drop('s11(dB)', axis=1)
        y = new_df['s11(dB)']

        # Split dataset
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

        # Train Random Forest model
        rf = RandomForestRegressor()
        rf.fit(x_train, y_train)

        # Save the model
        joblib.dump(rf, 'media/rf_model.pkl')

        # Make predictions
        y_pred = rf.predict(x_test)

        # Evaluate the model
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        r2 = r2_score(y_test, y_pred)

        
        # Prepare context data for rendering
        context = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
        }

        # Ensure that the static directory exists
        static_dir = os.path.join(settings.BASE_DIR, 'static')
        if not os.path.exists(static_dir):
            os.makedirs(static_dir)

        # Plot Actual vs. Predicted values
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.xlabel("Actual S11 Values")
        plt.ylabel("Predicted S11 Values")
        plt.title("Actual vs. Predicted S11 Values")
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.grid(True)
        plt.savefig(os.path.join(static_dir, 'actual_vs_predicted_s11.png'), dpi=300, bbox_inches='tight')
        plt.close()

       

        # Plot Train vs Test Predictions
        y_train_pred = rf.predict(x_train)
        y_test_pred = rf.predict(x_test)
        plt.figure(figsize=(12, 6))

        # Train Set
        plt.subplot(1, 2, 1)
        plt.scatter(y_train, y_train_pred, alpha=0.7, color='blue')
        plt.xlabel("Actual S11 Values (Train Set)")
        plt.ylabel("Predicted S11 Values (Train Set)")
        plt.title("Actual vs. Predicted S11 Values (Train Set)")
        plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        plt.grid(True)

        # Test Set
        plt.subplot(1, 2, 2)
        plt.scatter(y_test, y_test_pred, alpha=0.7, color='orange')
        plt.xlabel("Actual S11 Values (Test Set)")
        plt.ylabel("Predicted S11 Values (Test Set)")
        plt.title("Actual vs. Predicted S11 Values (Test Set)")
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.grid(True)

        # Save Train vs Test Predictions plot
        plt.tight_layout()
        plt.savefig(os.path.join(static_dir, 'train_vs_test_predictions.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # Render the results in the accuracy.html template
        return render(request, 'users/accuracy.html', context)

    # Default rendering for the initial page load
    return render(request, 'users/accuracy.html')

# views.py

from django.shortcuts import render
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load the trained model (make sure the path is correct)
model_path = 'media/rf_model.pkl'
rf = joblib.load(model_path)
def prediction(request):
    if request.method == 'POST':
        # Get data from the form
        freq = float(request.POST.get('freq'))
        length = float(request.POST.get('length'))
        width = float(request.POST.get('width'))
        slot_length = float(request.POST.get('slot_length'))
        slot_width = float(request.POST.get('slot_width'))

        # Create a new data point for prediction
        new_data = [[freq, length, width, slot_length, slot_width]]
        predicted_s11 = rf.predict(new_data)

        # Extract the predicted value and convert it to float explicitly
        predicted_value = float(predicted_s11[0])  # Force to float
        print(f"Predicted S11 Value: {predicted_value}")  # Print the predicted value
        print(f"Type of predicted_value: {type(predicted_value)}")  # Print the type

    # Initialize performance as 'Out of range' by default
        performance = 'Out of range'

        # Check performance category with detailed debugging
        if isinstance(predicted_value, (float, int)):  # Ensure it's a number
            print("Entering performance checks...")  # Debug statement
            if -2 < predicted_value <= 0:
                performance = 'Low'
                print("Condition for Bad performance met.")  # Debug statement
            elif -3 < predicted_value <= -2:
                performance = 'Poor'
                print("Condition for Poor performance met.")  # Debug statement
            elif -5 < predicted_value <= -3:
                performance = 'average'
                print("Condition for average performance met.")  # Debug statement
            elif -7 < predicted_value <= -5:
                performance = 'Good'
                print("Condition for Good performance met.")  # Debug statement
            elif -35 <= predicted_value < -7:
                performance = 'Excellent'
                print("Condition for Excellent performance met.")

        # Final output to the template
        return render(request, 'users/detection.html', {
            'predicted_s11': predicted_value,
            'performance': performance
        })


    return render(request, 'users/prediction.html')



def ViewDataset(request):
    dataset = os.path.join(settings.MEDIA_ROOT, 'dataset_antenna.csv')
    import pandas as pd
    df = pd.read_csv(dataset,nrows=100)
    df = df.to_html(index=None)
    return render(request, 'users/viewData.html', {'data': df})


from django.shortcuts import render, redirect
from .models import UserRegistrationModel
from django.contrib import messages

def UserRegisterActions(request):
    if request.method == 'POST':
        user = UserRegistrationModel(
            name=request.POST['name'],
            loginid=request.POST['loginid'],
            password=request.POST['password'],
            mobile=request.POST['mobile'],
            email=request.POST['email'],
            locality=request.POST['locality'],
            address=request.POST['address'],
            city=request.POST['city'],
            state=request.POST['state'],
            status='waiting'
        )
        user.save()
        messages.success(request,"Registration successful!")
    return render(request, 'UserRegistrations.html') 


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                data = {'loginid': loginid}
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})


def index(request):
    return render(request,"index.html")
