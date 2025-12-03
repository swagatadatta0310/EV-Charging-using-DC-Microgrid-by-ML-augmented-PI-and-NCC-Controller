% Simple System Identification Example in MATLAB
% Features: vdc, igd, igq, battery_voltage, charging_current
% Target: synthetic nonlinear "true_vdc" (like DC bus voltage)

clear; clc; close all;

%% 1) Synthetic data generation (match Python logic)
num_samples = 2000;

vdc_nominal = 1.0;           % p.u.
vdc_fluct   = 0.2;           % +/- range

charging_current_nominal = 200.0;  % A
charging_current_fluct   = 80.0;   % +/- range

battery_voltage_nominal = 400.0;   % V
battery_voltage_fluct   = 40.0;    % +/- range

% Features
vdc = vdc_nominal + (rand(num_samples,1) - 0.5) * vdc_fluct;
igd = charging_current_nominal + (rand(num_samples,1) - 0.5) * charging_current_fluct;
igq = normrnd(0, 10, num_samples, 1);  % near zero avg
battery_voltage = battery_voltage_nominal + (rand(num_samples,1) - 0.5) * battery_voltage_fluct;
charging_current = charging_current_nominal + (rand(num_samples,1) - 0.5) * charging_current_fluct;

% Stack features into matrix X
X = [vdc, igd, igq, battery_voltage, charging_current];

%% 2) Define synthetic "true" Vdc (nonlinear relation + noise)
true_vdc = ...
    0.7 .* vdc ...
    - 0.0005 .* (igd - charging_current_nominal) ...
    + 0.0002 .* (battery_voltage - battery_voltage_nominal) ...
    - 0.0001 .* igq ...
    + 0.02 .* sin(igd / 100.0) ...
    + 0.01 .* randn(num_samples,1);

y = true_vdc;   % target

%% 3) Train-test split (80% train, 20% test)
cv = cvpartition(num_samples, 'HoldOut', 0.2);
idxTrain = training(cv);
idxTest  = test(cv);

X_train = X(idxTrain,:);
X_test  = X(idxTest,:);
y_train = y(idxTrain,:);
y_test  = y(idxTest,:);

%% 4) Optional: standardize features
mu = mean(X_train,1);
sigma = std(X_train,[],1);
sigma(sigma == 0) = 1;  % avoid division by zero

X_train_norm = (X_train - mu) ./ sigma;
X_test_norm  = (X_test  - mu) ./ sigma;

%% 5) Train regression model (TreeBagger as Random-Forest-like)
numTrees = 200;
rfModel = TreeBagger(numTrees, X_train_norm, y_train, ...
                     'Method','regression', ...
                     'OOBPrediction','On');

% Out-of-bag MSE (optional)
oobPred = oobPredict(rfModel);
oobMSE  = mean((y_train - oobPred).^2);
fprintf('OOB MSE: %.5f\n', oobMSE);

%% 6) Predict on test data
y_pred = predict(rfModel, X_test_norm);

%% 7) Plot: System Identification – True vs Predicted Vdc
N = length(y_test);
t = (1:N)';   % sample index

figure('Color','w','Position',[100 100 900 400]);
plot(t, y_test, 'b', 'LineWidth', 1.5); hold on;
plot(t, y_pred, 'r--', 'LineWidth', 1.5);
grid on;
xlabel('Sample index');
ylabel('V_{dc} (p.u.)');
title('System Identification: True vs Predicted V_{dc}');
legend('True V_{dc}', 'Predicted V_{dc}', 'Location','best');
