import matplotlib.pyplot as plt

def rentals_by_hour(df):
    plt.figure(figsize=(10, 5))
    df.groupby('hr')['cnt'].mean().plot()
    plt.title('Average Bike Rentals by Hour')
    plt.xlabel('Hour')
    plt.ylabel('Average Rentals')
    plt.savefig('images/rentals_by_hour.png')
    plt.close()



def weather_impact(df):
    plt.figure(figsize=(8, 5))
    df.groupby('weathersit')['cnt'].mean().plot(kind='bar')
    plt.title('Weather Impact on Bike Rentals')
    plt.xlabel('Weather Situation')
    plt.ylabel('Average Rentals')
    plt.savefig('images/weather_impact.png')
    plt.close()



def rush_hour_analysis(df):
    plt.figure(figsize=(6, 5))
    df.groupby('is_rush_hour')['cnt'].mean().plot(kind='bar')
    plt.title('Rush Hour Analysis')
    plt.xlabel('Rush Hour')
    plt.ylabel('Average Rentals')
    plt.savefig('images/rush_hour_analysis.png')
    plt.close()



def feature_importance(model, X_columns):
    importance = model.feature_importances_
    plt.figure(figsize=(14, 7))
    bars = plt.bar(X_columns,importance,edgecolor='black',linewidth=1.2)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,height + 0.005,f'{height:.2f}',ha='center',fontsize=10)
    plt.title('Feature Importance Analysis',fontsize=22,fontweight='bold',pad=20)
    plt.xlabel('Features',fontsize=14,fontweight='bold')
    plt.ylabel('Importance Score',fontsize=14,fontweight='bold')
    plt.xticks(rotation=45,ha='right',fontsize=11)
    plt.grid(axis='y',linestyle='--',alpha=0.4)
    plt.tight_layout()
    plt.savefig('images/feature_importance.png',dpi=300,bbox_inches='tight')
    plt.close()


def model_comparison(dt_mae, rf_mae):
    models = ['Decision Tree', 'Random Forest']
    scores = [dt_mae, rf_mae]
    plt.figure(figsize=(8, 6))
    bars = plt.bar(models,scores,edgecolor='black',linewidth=1.5)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,height + 1,f'{height:.2f}',ha='center',fontsize=12,fontweight='bold')
    plt.title('Model MAE Comparison',fontsize=20,fontweight='bold',pad=20)
    plt.xlabel('Models',fontsize=14,fontweight='bold')
    plt.ylabel('MAE Score',fontsize=14,fontweight='bold')
    plt.grid(axis='y',linestyle='--',alpha=0.4)
    plt.tight_layout()
    plt.savefig('images/model_comparison.png',dpi=300,bbox_inches='tight')
    plt.close()