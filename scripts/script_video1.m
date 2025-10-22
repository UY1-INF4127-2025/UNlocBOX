clear; close all; clc;
init_unlocbox;

% --- 1. Charger une image ---
img = im2double(imread('cameraman.jpg'));
sigma = 0.05;
y = img + sigma * randn(size(img));

figure;
subplot(1,2,1); imshow(img); title('Originale');
subplot(1,2,2); imshow(y); title('Bruitée');

% --- 2. Paramètres ---
lambda = 0.05;

% --- 3. f1(x) = 0.5||x - y||² ---
f1.eval = @(x) 0.5 * norm(x(:) - y(:), 2)^2;
f1.grad = @(x) x - y;
f1.beta = 1;

% --- 4. f2(x) = λ * ||x||_TV ---
param_tv.verbose = 0;
f2.prox = @(x, T) prox_tv(x, T * lambda, param_tv);
f2.eval = @(x) lambda * norm_tv(x);  % ⚠️ utilisation de norm_tv

% --- 5. Paramètres solveur ---
param.verbose = 1;
param.maxit = 200;
param.tol = 1e-6;
param.gamma = 1 / f1.beta;
param.method = 'fista';

% --- 6. Résolution ---
x_denoised = solvep(y, {f1, f2}, param);

% --- 7. Résultats ---
figure;
subplot(1,3,1); imshow(img); title('Originale');
subplot(1,3,2); imshow(y); title('Bruitée');
subplot(1,3,3); imshow(x_denoised); title('Débruitée');

fprintf('PSNR avant : %.2f dB\n', psnr(y, img));
fprintf('PSNR après : %.2f dB\n', psnr(x_denoised, img));
