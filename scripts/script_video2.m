clear; close all; clc;
addpath(genpath(pwd));  
init_unlocbox();


x_true = im2double(imread('cameraman.jpg'));

% Si l'image est RGB, la convertir en grayscale
if ndims(x_true) == 3
    x_true = rgb2gray(x_true);
end

[n, m] = size(x_true);

mask = rand(n, m) > 0.5;
y = x_true .* mask;


% Afficher l’image originale et masquée
figure;
subplot(1,2,1); imshow(x_true, []); title('Image originale');
subplot(1,2,2); imshow(y, []); title('Image avec pixels manquants');




% Paramètre de régularisation (à ajuster selon le bruit)
lambda = 0.05;

% ---- Fonction 1 : fidélité aux données ----
% f1(x) = (1/2)*||M(x - y)||^2
f1.prox = @(x, T) (x + T.*mask.*y) ./ (1 + T.*mask);
f1.eval = @(x) 0.5 * norm(mask(:) .* (x(:) - y(:)), 2)^2;

% ---- Fonction 2 : régularisation TV ----
% f2(x) = lambda * TV(x)
f2.prox = @(x, T) prox_tv(x, lambda*T);
f2.eval = @(x) lambda * norm_tv(x);

param.verbose = 2;   % 0 = silencieux, 1 = résumé, 2 = complet
param.maxit = 200;   % nombre max d’itérations
param.tol = 1e-4;    % critère d’arrêt (tolérance)
param.lambda = 1;    % facteur de relaxation du solveur

[x_reconstructed, info] = solvep(y, {f1, f2}, param);


figure;
subplot(1,3,1); imshow(x_true, []); title('Image originale');
subplot(1,3,2); imshow(y, []); title('Image masquée');
subplot(1,3,3); imshow(x_reconstructed, []); title('Image reconstruite');

%Étape 7 - Analyse de convergence


disp('--------------------------');
disp(' Résumé du solveur UNLocBoX ');
disp('--------------------------');
disp(info);
fprintf('Nombre d’itérations : %d\n', info.iter);
fprintf('Valeur finale de la fonction objectif : %.5f\n', info.final_eval);
fprintf('Temps total : %.2f secondes\n', info.time);

%  Étape 8 - Comparaison visuelle
figure;
imshow(abs(x_true - x_reconstructed), []);
title('Erreur absolue entre image originale et reconstruite');
colormap('hot'); colorbar;

