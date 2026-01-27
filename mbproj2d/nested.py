# Copyright (C) 2023 Jeremy Sanders <jeremy@jeremysanders.net>
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation; either
# version 3 of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

# This module is intended to replace mcmc. It supports saving chains
# incrementally and restarting and extending them later

import time
import os.path
import logging

import numpy as N
import h5py

from .forkparallel import ForkQueuePool
from .fit import Likelihood

import dynesty
#from timeit import default_timer as timer
import dill
import dynesty.utils
dynesty.utils.pickle_module = dill

from scipy.special import factorial

# Note these have to be at the top of the namespace to work with the multiprocessing (something about pickling failing) rather than inside the class
def testLikeFunc(parvals, ns):
    """Function to evaluate likelihood."""
    mcmcpars = ns.fit.pars.copy()
    #start = timer()
    mcmcpars.setFree(parvals)
    like = Likelihood(ns.fit.images, ns.fit.model, mcmcpars, add_prior=False)
    like.total += ns.loglike0
    #end = timer()
    #print(end - start)
    #print(like.total)
    return like.total

def testPriorTransform(u, pars):
    """Function to transform from unit hypercube to physical parameter space."""
    mcmcpars = pars.copy()
    parvals = N.array(u)
    mcmcpars.setFree(parvals) # parvals should be unit hypercube
    for p in mcmcpars.freeKeys():
        mcmcpars[p].calcFromUnit()
    return mcmcpars.freeVals()

class nestedSampler:
    """Base nested sampler class."""

    def __init__(self, fit):
        self.fit = fit
        self.getLogLike0()

    def getLogLike0(self):
        """Get constant normalization factor for the likelihood"""
        loglike0 = 0.
        for image in self.fit.images:
            loglike0 += N.sum(N.log(factorial(image.imagearr)))
        self.loglike0 = -loglike0
        return

    def getLikeFunc(self):
        """Return function to evaluate likelihood."""
        mcmcpars = self.fit.pars.copy()
        def likefunc(parvals):
            #start = timer()
            mcmcpars.setFree(parvals)
            like = Likelihood(self.fit.images, self.fit.model, mcmcpars, add_prior=False)
            #end = timer()
            #print(end - start)
            return like.total
        return likefunc

    def priorTransform(self):
        """Return function to transform from unit hypercube to physical parameter space."""
        mcmcpars = self.fit.pars.copy()
        def priorfunc(u):
            parvals = N.array(u)
            mcmcpars.setFree(parvals) # parvals should be unit hypercube
            for p in mcmcpars.freeKeys():
                mcmcpars[p].calcFromUnit()
            return mcmcpars.freeVals()
        return priorfunc
                
    def makePool(self, nprocesses, likefunc):
        """Make parallel Pool.

        :param int nprocesses: number of processes (<=1 means no fork pool)
        """
        return None if nprocesses <= 1 else ForkQueuePool(
            likefunc, nprocesses)

    def inner_sample(self, store, nsteps, progress=True):
        """Do nested sampling.

        Override this for a particular sampler.
        """
        pass

    def sample(self, store, progress=True):
        """Sample to MCMCStore.

        :param store: MCMCStore object

        Returns results from sampler.
        """
        
        logging.info(f"nestedSampler: running nested sampler")
        results = self.inner_sample(store, progress=progress)
        logging.info(f"nestedSampler: done")
        #store.flush()
        return results

class nestedSamplerDynesty(nestedSampler):
    """Sample fit using dynesty.

    :param fit: Fit object
    :param int nwalkers: Number of walkers
    :param int nprocesses: Number of processes to use
    :param float initspread: Spread to add to initial parameters
    """

    def __init__(self, fit, nprocesses=1, checkfile=None, sampler_kwargs={}, run_kwargs={}):
        nestedSampler.__init__(self, fit)
        self.nprocesses = nprocesses
        self.npars = fit.pars.numFree()
        self.checkfile = checkfile
        self.sampler_kwargs = sampler_kwargs
        self.run_kwargs = run_kwargs

    def inner_sample(self, store, progress=True):
        """Do nested sampling.

        :param store: MCMCStore object
        """
        logging.info(f"nestedSamplerDynesty: setting up DynamicNestedSampler")

        myresume = False
        if os.path.exists(self.checkfile):
            print('Resuming from', self.checkfile)
            myresume = True
            
        likefunc = testLikeFunc #self.getLikeFunc()
        ptform = testPriorTransform #self.priorTransform()
        if self.nprocesses > 1:
            #pool = self.makePool(self.nprocesses, likefunc)
            with dynesty.pool.Pool(self.nprocesses, likefunc, ptform,
                                   logl_args=((self,)), ptform_args=((self.fit.pars,))
                                   ) as pool:
                if myresume:
                    sampler = dynesty.DynamicNestedSampler.restore(self.checkfile, pool=pool)
                else:
                    sampler = dynesty.DynamicNestedSampler(
                        pool.loglike,
                        pool.prior_transform,
                        self.npars,
                        pool=pool,
                        **self.sampler_kwargs,
                        )

                sampler.run_nested(checkpoint_file=self.checkfile, print_progress=progress, resume=myresume, **self.run_kwargs)
        else:
            if myresume:
                sampler = dynesty.DynamicNestedSampler.restore(self.checkfile)
            else:
                sampler = dynesty.DynamicNestedSampler(
                    likefunc,
                    ptform,
                    self.npars,
                    logl_args=((self,)), ptform_args=((self.fit.pars,)),
                    **self.sampler_kwargs,
                    )

            sampler.run_nested(checkpoint_file=self.checkfile, print_progress=progress, resume=myresume, **self.run_kwargs)

        #logging.info(f"nestedSamplerDynesty: sampling {nsteps}")
        #for result in sampler.sample(
        #        p0,
        #        iterations=nsteps,
        #        store=False,
        #        progress=progress):
        #    store.add(result.coords, result.log_prob)

        return sampler.results
