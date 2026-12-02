import torch 
import torch.nn as nn
import torch.optim as optim

# Charging time in minutes
charging_time = torch.tensor([
    [0.0], [5.0], [10.0], [15.0], [20.0], [25.0], [30.0], [35.0], [40.0], [45.0],
    [50.0], [55.0], [60.0], [65.0], [70.0], [75.0], [80.0], [85.0], [90.0], [95.0],
    [100.0], [105.0], [110.0], [115.0], [120.0]
], dtype=torch.float32)

# Battery charge percentage
battery_percent = torch.tensor([
    [2.0], [12.0], [24.0], [35.0], [46.0], [55.0], [63.0], [70.0], [76.0], [81.0],
    [85.0], [88.0], [91.0], [93.0], [95.0], [96.5], [97.5], [98.2], [98.8], [99.2],
    [99.5], [99.7], [99.8], [99.9], [100.0]
], dtype=torch.float32)


charging_time_norm = (charging_time - charging_time.mean()) / charging_time.std()
battery_percent_norm = (battery_percent - battery_percent.mean()) / battery_percent.std()

model = nn.Sequential(
                        nn.Linear(1,8),
                        nn.ReLU(),
                        nn.Linear(8,1)
)

loss_function = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(4000):
    optimizer.zero_grad()
    output = model(charging_time_norm)
    loss = loss_function(output, battery_percent_norm)
    loss.backward()
    optimizer.step()
    
print(f'Loss: {loss.item():.2f}')

value = 5.0 #charging time
with torch.no_grad():
    assume = torch.tensor([[value]], dtype=torch.float32)
    normal = (assume - charging_time.mean()) / charging_time.std()
    prediction = model(normal)
    outcome = (prediction * battery_percent.std()) + battery_percent.mean()
    
print(f'For {value} Minutes you will get {outcome.item():.2f}% charge.') 
