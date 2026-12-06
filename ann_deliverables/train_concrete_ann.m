% Train a four-input, two-output concrete-strength ANN.
% Complete concrete_ann_data_template.csv before running this script.

rng(2026, 'twister');

scriptDir = fileparts(mfilename('fullpath'));
dataFile = fullfile(scriptDir, 'concrete_ann_data_template.csv');
outputDir = fullfile(scriptDir, 'ann_results');
hiddenSizes = 5:15;
inputNames = {'Cement_pct', 'SilicaFume_pct', 'HealingAgent_pct', 'TestAge_days'};
outputNames = {'CompressiveStrength_MPa', 'FlexuralStrength_MPa'};
numericNames = [inputNames, outputNames];

if ~isfile(dataFile)
    error('ANN:MissingDataFile', ...
        'Data file "%s" was not found. Copy and complete the supplied CSV template.', dataFile);
end

requiredNames = [{'MixID'}, numericNames];
importOptions = detectImportOptions(dataFile);
missingNames = setdiff(requiredNames, importOptions.VariableNames);
if ~isempty(missingNames)
    error('ANN:MissingColumns', 'Missing required CSV columns: %s', ...
        strjoin(missingNames, ', '));
end

importOptions = setvartype(importOptions, numericNames, 'double');
data = readtable(dataFile, importOptions);
for i = 1:numel(numericNames)
    if ~isnumeric(data.(numericNames{i}))
        error('ANN:NonNumericColumn', ...
            'Column "%s" must contain numeric values.', numericNames{i});
    end
end

mixIds = string(data.MixID);
if any(ismissing(mixIds))
    error('ANN:InvalidMixIds', ...
        'MixID must be present for every row so records can be grouped by mix.');
end

numericData = data{:, numericNames};
if any(~isfinite(numericData(:)))
    error('ANN:IncompleteData', ...
        ['The CSV contains blank or non-finite numeric values. Supply measured ' ...
         'compressive and flexural strengths for every MixID/TestAge_days row. ' ...
         'No values are inferred from manuscript trend descriptions.']);
end

if numel(unique(data.TestAge_days)) < 2
    error('ANN:InsufficientAges', ...
        'Curing age is an input; supply measurements at two or more ages.');
end

X = data{:, inputNames};
Y = data{:, outputNames};
nSamples = size(X, 1);
uniqueMixIds = unique(mixIds, 'stable');
nMixGroups = numel(uniqueMixIds);
if nMixGroups < 10
    error('ANN:InsufficientSamples', ...
        'At least 10 distinct MixID groups are required for train/validation/test sets.');
end
if nMixGroups < 30
    warning('ANN:SmallDataset', ...
        ['Only %d distinct mixes are available. With a 70/15/15 group split, ' ...
         'architecture selection and test metrics will be highly uncertain.'], ...
        nMixGroups);
end

% Keep every age record for a mix in one partition to prevent mix leakage.
order = randperm(nMixGroups);
nTestGroups = round(0.15 * nMixGroups);
nValidationGroups = round(0.15 * nMixGroups);
nTrainGroups = nMixGroups - nValidationGroups - nTestGroups;
trainMixIds = uniqueMixIds(order(1:nTrainGroups));
validationMixIds = uniqueMixIds(order(nTrainGroups + 1: ...
    nTrainGroups + nValidationGroups));
testMixIds = uniqueMixIds(order(nTrainGroups + nValidationGroups + 1:end));
trainIdx = find(ismember(mixIds, trainMixIds));
validationIdx = find(ismember(mixIds, validationMixIds));
testIdx = find(ismember(mixIds, testMixIds));
nTrain = numel(trainIdx);
nValidation = numel(validationIdx);
nTest = numel(testIdx);

% Fit normalization ranges on training data only to avoid information leakage.
[~, inputSettings] = mapminmax(X(trainIdx, :)', 0, 1);
Xnormalized = mapminmax('apply', X', inputSettings);
[~, targetSettings] = mapminmax(Y(trainIdx, :)', 0, 1);
Ynormalized = mapminmax('apply', Y', targetSettings);
targetRanges = max(Y(trainIdx, :), [], 1) - min(Y(trainIdx, :), [], 1);
targetRanges(targetRanges == 0) = 1;

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

dataSummary = table(string([inputNames, outputNames])', ...
    min([X, Y], [], 1)', max([X, Y], [], 1)', mean([X, Y], 1)', ...
    'VariableNames', {'Variable', 'Minimum', 'Maximum', 'Mean'});
writetable(dataSummary, fullfile(outputDir, 'data_summary.csv'));
disp(dataSummary);

partitionNames = {'Train', 'Validation', 'Test'};
partitionIndices = {trainIdx, validationIdx, testIdx};
resultRows = cell(0, 7);
validationMeanNormalizedRMSE = nan(numel(hiddenSizes), 1);
validationMeanR2 = nan(numel(hiddenSizes), 1);
candidateNets = cell(numel(hiddenSizes), 1);
candidateRecords = cell(numel(hiddenSizes), 1);
candidatePredictions = cell(numel(hiddenSizes), 1);

for candidate = 1:numel(hiddenSizes)
    hiddenCount = hiddenSizes(candidate);
    net = fitnet(hiddenCount, 'trainlm');
    net.inputs{1}.processFcns = {};
    net.outputs{2}.processFcns = {};
    net.layers{1}.transferFcn = 'tansig';
    net.layers{2}.transferFcn = 'purelin';
    net.divideFcn = 'divideind';
    net.divideParam.trainInd = trainIdx;
    net.divideParam.valInd = validationIdx;
    net.divideParam.testInd = testIdx;
    net.trainParam.showWindow = false;
    net.trainParam.showCommandLine = false;

    [net, trainingRecord] = train(net, Xnormalized, Ynormalized);
    predictions = mapminmax('reverse', net(Xnormalized), targetSettings)';

    validationMetrics = calculateMetrics(Y(validationIdx, :), predictions(validationIdx, :));
    validationMeanNormalizedRMSE(candidate) = ...
        mean(validationMetrics.RMSE ./ targetRanges);
    validR2 = validationMetrics.R2(isfinite(validationMetrics.R2));
    if isempty(validR2)
        validationMeanR2(candidate) = -Inf;
    else
        validationMeanR2(candidate) = mean(validR2);
    end

    for outputIndex = 1:numel(outputNames)
        for partitionIndex = 1:numel(partitionNames)
            sampleIndices = partitionIndices{partitionIndex};
            metrics = calculateMetrics(Y(sampleIndices, outputIndex), ...
                predictions(sampleIndices, outputIndex));
            resultRows(end + 1, :) = {hiddenCount, outputNames{outputIndex}, ...
                partitionNames{partitionIndex}, metrics.R, metrics.R2, ...
                metrics.MSE, metrics.RMSE}; %#ok<SAGROW>
        end
    end

    candidateNets{candidate} = net;
    candidateRecords{candidate} = trainingRecord;
    candidatePredictions{candidate} = predictions;
end

% Select architecture on validation performance; reserve the test split for final evaluation.
[~, ranking] = sortrows([validationMeanNormalizedRMSE, -validationMeanR2], [1 2]);
bestCandidate = ranking(1);
bestHiddenCount = hiddenSizes(bestCandidate);
bestNet = candidateNets{bestCandidate};
bestTrainingRecord = candidateRecords{bestCandidate};
bestPredictions = candidatePredictions{bestCandidate};

metricsTable = cell2table(resultRows, 'VariableNames', ...
    {'HiddenNeurons', 'Output', 'Split', 'PearsonR', 'R2', 'MSE_MPa2', 'RMSE_MPa'});
writetable(metricsTable, fullfile(outputDir, 'architecture_metrics.csv'));

fprintf(['Samples: %d across %d mixes; train %d/%d, validation %d/%d, ' ...
    'test %d/%d (samples/mixes)\n'], nSamples, nMixGroups, nTrain, ...
    nTrainGroups, nValidation, nValidationGroups, nTest, nTestGroups);
fprintf('Curing ages included: %s days\n', ...
    strjoin(string(unique(data.TestAge_days))', ', '));
fprintf(['Selected architecture: 4-%d-2 (lowest mean range-normalized validation RMSE; ' ...
    'mean validation R2 breaks ties)\n'], ...
    bestHiddenCount);
selectedMetrics = metricsTable(metricsTable.HiddenNeurons == bestHiddenCount, :);
writetable(selectedMetrics, fullfile(outputDir, 'selected_metrics.csv'));
disp(selectedMetrics);

splitLabels = strings(nSamples, 1);
for partitionIndex = 1:numel(partitionNames)
    splitLabels(partitionIndices{partitionIndex}) = partitionNames{partitionIndex};
end
predictionTable = table(mixIds, data.TestAge_days, splitLabels, ...
    Y(:, 1), bestPredictions(:, 1), abs(Y(:, 1) - bestPredictions(:, 1)), ...
    Y(:, 2), bestPredictions(:, 2), abs(Y(:, 2) - bestPredictions(:, 2)), ...
    'VariableNames', {'MixID', 'TestAge_days', 'Split', ...
    'CompressiveMeasured_MPa', 'CompressivePredicted_MPa', ...
    'CompressiveAbsoluteError_MPa', 'FlexuralMeasured_MPa', ...
    'FlexuralPredicted_MPa', 'FlexuralAbsoluteError_MPa'});
writetable(predictionTable, fullfile(outputDir, 'sample_predictions.csv'));

save(fullfile(outputDir, 'best_concrete_ann.mat'), 'bestNet', ...
    'bestHiddenCount', 'bestTrainingRecord', 'inputNames', 'outputNames', ...
    'inputSettings', 'targetSettings', 'trainIdx', 'validationIdx', 'testIdx', ...
    'bestPredictions', 'mixIds', 'trainMixIds', 'validationMixIds', 'testMixIds');

makeRegressionFigure(Y, bestPredictions, partitionIndices, ...
    partitionNames, outputNames, outputDir);
makeComparisonFigure(Y, bestPredictions, partitionIndices, ...
    partitionNames, outputNames, outputDir);
makeAbsoluteErrorFigure(Y, bestPredictions, outputNames, outputDir);
makePerformanceFigure(bestTrainingRecord, outputDir);

function metrics = calculateMetrics(actual, predicted)
    residual = actual - predicted;
    metrics.MSE = mean(residual .^ 2, 1);
    metrics.RMSE = sqrt(metrics.MSE);
    totalVariation = sum((actual - mean(actual, 1)) .^ 2, 1);
    metrics.R2 = 1 - sum(residual .^ 2, 1) ./ totalVariation;
    metrics.R2(totalVariation == 0) = NaN;
    centeredActual = actual - mean(actual, 1);
    centeredPredicted = predicted - mean(predicted, 1);
    correlationDenominator = sqrt(sum(centeredActual .^ 2, 1) .* ...
        sum(centeredPredicted .^ 2, 1));
    metrics.R = sum(centeredActual .* centeredPredicted, 1) ./ ...
        correlationDenominator;
    metrics.R(correlationDenominator == 0) = NaN;
end

function makeRegressionFigure(actual, predicted, partitionIndices, ...
        partitionNames, outputNames, outputDir)
    figure('Color', 'white', 'Name', 'Regression plots');
    tiledlayout(numel(outputNames), numel(partitionNames), ...
        'TileSpacing', 'compact', 'Padding', 'compact');
    for outputIndex = 1:numel(outputNames)
        for partitionIndex = 1:numel(partitionNames)
            idx = partitionIndices{partitionIndex};
            nexttile;
            x = actual(idx, outputIndex);
            y = predicted(idx, outputIndex);
            scatter(x, y, 42, 'filled');
            hold on;
            bounds = [min([x; y]), max([x; y])];
            if bounds(1) == bounds(2)
                bounds = bounds + [-1, 1];
            end
            plot(bounds, bounds, 'k--', 'LineWidth', 1);
            xlim(bounds);
            ylim(bounds);
            grid on;
            axis square;
            regressionMetrics = calculateMetrics(x, y);
            title(sprintf('%s - %s (R = %.3f, R^2 = %.3f)', ...
                outputNames{outputIndex}, partitionNames{partitionIndex}, ...
                regressionMetrics.R, regressionMetrics.R2));
            xlabel('Measured (MPa)');
            ylabel('Predicted (MPa)');
        end
    end
    exportgraphics(gcf, fullfile(outputDir, 'regression_r2.png'), 'Resolution', 300);
end

function makeComparisonFigure(actual, predicted, partitionIndices, ...
        partitionNames, outputNames, outputDir)
    figure('Color', 'white', 'Name', 'Measured and predicted');
    tiledlayout(numel(outputNames), 1, 'TileSpacing', 'compact');
    colors = lines(numel(partitionNames));
    for outputIndex = 1:numel(outputNames)
        nexttile;
        plot(1:size(actual, 1), actual(:, outputIndex), 'k-o', ...
            'LineWidth', 1.2, 'DisplayName', 'Measured');
        hold on;
        for partitionIndex = 1:numel(partitionNames)
            idx = partitionIndices{partitionIndex};
            scatter(idx, predicted(idx, outputIndex), 42, colors(partitionIndex, :), ...
                'filled', 'DisplayName', partitionNames{partitionIndex});
        end
        grid on;
        xlabel('Sample index');
        ylabel('Strength (MPa)');
        title(strrep(outputNames{outputIndex}, '_', ' '));
        legend('Location', 'best');
    end
    exportgraphics(gcf, fullfile(outputDir, 'measured_vs_predicted.png'), ...
        'Resolution', 300);
end

function makeAbsoluteErrorFigure(actual, predicted, outputNames, outputDir)
    figure('Color', 'white', 'Name', 'Absolute errors');
    tiledlayout(numel(outputNames), 1, 'TileSpacing', 'compact');
    for outputIndex = 1:numel(outputNames)
        nexttile;
        stem(1:size(actual, 1), abs(actual(:, outputIndex) - predicted(:, outputIndex)), ...
            'filled');
        grid on;
        xlabel('Sample index');
        ylabel('Absolute error (MPa)');
        title(strrep(outputNames{outputIndex}, '_', ' '));
    end
    exportgraphics(gcf, fullfile(outputDir, 'absolute_error.png'), 'Resolution', 300);
end

function makePerformanceFigure(trainingRecord, outputDir)
    figure('Color', 'white', 'Name', 'Training performance');
    plot(trainingRecord.epoch, trainingRecord.perf, 'LineWidth', 1.4, ...
        'DisplayName', 'Train');
    hold on;
    if isfield(trainingRecord, 'vperf') && ~isempty(trainingRecord.vperf)
        plot(trainingRecord.epoch, trainingRecord.vperf, 'LineWidth', 1.4, ...
            'DisplayName', 'Validation');
    end
    if isfield(trainingRecord, 'tperf') && ~isempty(trainingRecord.tperf)
        plot(trainingRecord.epoch, trainingRecord.tperf, 'LineWidth', 1.4, ...
            'DisplayName', 'Test');
    end
    grid on;
    xlabel('Epoch');
    ylabel('MSE (normalized targets)');
    title('Training performance');
    legend('Location', 'best');
    exportgraphics(gcf, fullfile(outputDir, 'training_performance.png'), ...
        'Resolution', 300);
end
