"""
This module used as a storage for the test_data.py module. 

Date: 09/15/2023
Author: Salma Borchani

"""


# Importing packages
import os

import pytest
import pandas as pd


def pytest_addoption(parser):

    """
    this function used to get parameters coming from MLProject
    we use parser.adoption() to store the parameters our other functions can
    easily access this parameters using the request.config.option.parameter_name
    
    """
    
    parser.addoption("--csv", action="store")
    parser.addoption("--ref", action="store")
    parser.addoption("--kl_threshold", action="store")
    parser.addoption("--min_price", action="store")
    parser.addoption("--max_price", action="store")

def load_csv(name):
    """
    Read a CSV given either a local file path or a W&B artifact name
    (e.g. clean_data.csv:latest). Local paths let the tests run without W&B,
    for example in CI on the sample data.
    """
    if os.path.isfile(name):
        return pd.read_csv(name)

    import wandb

    run = wandb.init(job_type="data_tests", resume=True)
    return pd.read_csv(run.use_artifact(name).file())


#============================================ data fixture =====================================

@pytest.fixture(scope='session')
def data(request):

    """
    this function will read the --csv dataset (local file or W&B artifact)
    and return the dataframe

    Input: request 
    Output: df (dataframe)
    """

    # failing the test if we doesn't pass the csv parameter
    if request.config.option.csv is None:
        pytest.fail("You must provide the --csv option on the command line")

    return load_csv(request.config.option.csv)


#============================================ ref_data fixture =====================================


@pytest.fixture(scope='session')
def ref_data(request):

    """
    this function will read the --ref reference dataset (local file or
    W&B artifact) and return the dataframe

    Input: request
    Output: df (dataframe)
    
    """

    if request.config.option.ref is None:
        pytest.fail("You must provide the --ref option on the command line")

    return load_csv(request.config.option.ref)


#============================================ kl_threshold fixture =====================================


@pytest.fixture(scope='session')
def kl_threshold(request):

    """
    
    this function will return the kl_threshold value 

    Input: request
    Output: kl_threshold (float)

    """
    # getting the kl_threshold value from the parameters
    kl_threshold = request.config.option.kl_threshold

    if kl_threshold is None:
        pytest.fail("You must provide a threshold for the KL test")

    return float(kl_threshold)


#============================================ min_price fixture =====================================


@pytest.fixture(scope='session')
def min_price(request):

    """
    this function will return the min_price variable

    Input: request
    Output: min_price (float)
    
    """
    
    # getting the min_price parameter 
    min_price = request.config.option.min_price

    if min_price is None:
        pytest.fail("You must provide min_price")

    return float(min_price)


#============================================ max_price fixture =====================================


@pytest.fixture(scope='session')
def max_price(request):

    """
    this function will return the max_price value

    Input: request
    Output: max_price (float)

    """
    
    # getting the max_price parameters
    max_price = request.config.option.max_price

    if max_price is None:
        pytest.fail("You must provide max_price")

    return float(max_price)

