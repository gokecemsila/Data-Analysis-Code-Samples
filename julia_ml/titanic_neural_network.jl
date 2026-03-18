# ADA449 coursework sample
# Titanic survival prediction with preprocessing, normalization,
# and comparison of multiple neural network architectures in Julia.

using LinearAlgebra, Zygote, ForwardDiff, Printf
using CSV, DataFrames
using StatsBase: mean
using Parameters
using Distributions
using Random
using Flux
using PyPlot
using CategoricalArrays
using MLDataUtils

const student_number::Int64 = 1118505616

function preprocess(df::DataFrame)
    select!(df, Not([:Name, :Ticket, :Cabin]))

    #categorical variables
    df.Sex = categorical(df.Sex)
    df.Embarked = categorical(df.Embarked)

    #one hot enc
    sexes = unique(df.Sex)
    embarkeds = unique(df.Embarked)

    for sex in sexes
        df[!, "Sex_$(sex)"] = Float32.(df.Sex .== sex)
    end
    for embarked in embarkeds
        df[!, "Embarked_$(embarked)"] = Float32.(df.Embarked .== embarked)
    end

    #drop sex & embarked
    select!(df, Not([:Sex, :Embarked]))

    #numerical vals to float so it doesnt get messy
    for col in names(df)
        if eltype(df[!, col]) <: Number
            df[!, col] = Float32.(df[!, col])
        end
    end

    return df
end

function normalize(df::DataFrame)
    # Min-max normalization for numeric columns.

    for col in names(df)
        if eltype(df[!, col]) <: Number
            min_val = minimum(df[!, col])
            max_val = maximum(df[!, col])
            if max_val != min_val
                df[!, col] = (df[!, col] .- min_val) ./ (max_val - min_val)
            else
                df[!, col] = zeros(size(df[!, col]))  # or use 0.5 to indicate no variation
            end
        end
    end
    return df
end

function split_target(df::DataFrame, target_column::Symbol=:Survived)
    # Split the dataframe into features and target.

    X = Matrix{Float32}(select(df, Not(target_column)))  # Features matrix
    y = Vector{Float32}(df[:, target_column])             # Target vector
    return X, y
end

function train_test_split(X, y, train_ratio=0.8)
    # Split observations into train and test sets.

    n = size(X, 1)
    train_indices, test_indices = MLDataUtils.splitobs(1:n, at=train_ratio)
    X_train, X_test = X[train_indices, :], X[test_indices, :]
    y_train, y_test = y[train_indices], y[test_indices]
    return X_train, y_train, X_test, y_test
end

function modeldef(X_train)
    # Define three network sizes for comparison.

    models = [
        Chain(Dense(size(X_train, 2), 16, relu), Dense(16, 1, sigmoid)),
        Chain(Dense(size(X_train, 2), 32, relu), Dense(32, 16, relu), Dense(16, 1, sigmoid)),
        Chain(Dense(size(X_train, 2), 64, relu), Dense(64, 32, relu), Dense(32, 16, relu), Dense(16, 1, sigmoid))
    ]
    return models
end


function train_model!(model, X_train, y_train, X_test, y_test, lr, epochs, batch_size)
    # Define the loss function
    # Ensure that y_train and y_test are the correct shape, and adjust the agg keyword
    loss(x, y) = Flux.binarycrossentropy(model(x), y, agg=mean)

    # Set up the optimizer
    opt = Flux.ADAM(lr)
    train_data = Flux.DataLoader((X_train', y_train'), batchsize=batch_size, shuffle=true)
    test_data = Flux.DataLoader((X_test', y_test'), batchsize=batch_size)

    # Initialize containers for storing loss values
    train_losses = Float32[]
    test_losses = Float32[]

    for epoch in 1:epochs
        temp_train_loss = 0.0f0
        temp_test_loss = 0.0f0
        counter_train = 0
        counter_test = 0

        # Training loop
        for (x, y) in train_data
            gs = Flux.gradient(() -> loss(x, y), Flux.params(model))
            Flux.Optimise.update!(opt, Flux.params(model), gs)
            temp_train_loss += loss(x, y)
            counter_train += 1
        end
        push!(train_losses, temp_train_loss / counter_train)

        # Testing loop
        for (x, y) in test_data
            temp_test_loss += loss(x, y)
            counter_test += 1
        end
        push!(test_losses, temp_test_loss / counter_test)

        # Print training progress
        println("Epoch $epoch: Train Loss = $(temp_train_loss / counter_train), Test Loss = $(temp_test_loss / counter_test)")
    end

    return train_losses, test_losses
end



function plotfig(train_losses::Vector{Float32}, test_losses::Vector{Float32}, model_index::Int)
    # Plot and save train/test learning curves.

    epochs = 1:length(train_losses)
    figure()
    plot(epochs, train_losses, label="Train Loss")
    plot(epochs, test_losses, label="Test Loss")
    xlabel("Epochs")
    ylabel("Loss")
    title("Learning Curve for Model $model_index")
    legend()
    savefig("model_$model_index.png")
    close()
end

Random.seed!(42)
train_df = CSV.read("./train.csv", DataFrame)
train_df = dropmissing(train_df)
train_df = preprocess(train_df)



# Prepare data
X_train, y_train = split_target(train_df)
train_df = normalize(train_df)
X, y = split_target(train_df)
X_train, y_train, X_test, y_test = train_test_split(X, y)

# Define models
models = modeldef(X_train)
learning_rates = [0.1, 0.01, 0.001]
epochs = 100
batch_size = 32

# Train models and save learning curves
for (i, (model, lr)) in enumerate(zip(models, learning_rates))
    println("Training model $i with learning rate $lr")
    train_losses, test_losses = train_model!(model, X_train, y_train, X_test, y_test, lr, epochs, batch_size)
    plotfig(train_losses, test_losses, i)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @assert student_number != 0
    println("Seems everything is ok!!!")
end